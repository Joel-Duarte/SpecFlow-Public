use std::collections::HashMap;
use std::sync::OnceLock;

use serde_json::Value;

use crate::predict::slots::{normalize_for_match, tokenize_words};
use crate::types::{ToolId, ToolSpec};

const RETRIEVAL_STOPWORDS: &[&str] = &[
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on", "at", "for",
    "with", "by", "from", "as", "it", "its", "this", "that", "my", "your", "our", "me", "you",
    "we", "they", "can", "could", "would", "should", "will", "do", "does", "did", "have", "has",
    "had", "get", "got", "show", "tell", "give", "please", "hey", "hi", "hello", "how", "what",
    "when", "where", "who", "why", "any", "some", "all", "or", "and", "not", "no", "yes", "about",
    "into", "up", "out", "doing", "thanks", "lot", "very", "helpful", "os", "as", "um", "uma",
    "de", "do", "da", "dos", "das", "em", "no", "na", "para", "por", "com", "que", "qual", "como",
    "meu", "minha", "ola", "oi", "tudo", "bem",
];

fn is_retrieval_stopword(word: &str) -> bool {
    static SET: OnceLock<std::collections::HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| RETRIEVAL_STOPWORDS.iter().copied().collect())
        .contains(word)
}

#[inline]
fn fnv1a_init() -> u64 {
    0xcbf29ce484222325
}

#[inline]
fn fnv1a_feed(mut hash: u64, bytes: &[u8]) -> u64 {
    const PRIME: u64 = 0x100000001b3;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

#[inline]
fn hash_prefixed(prefix: &[u8], a: &[u8]) -> u64 {
    fnv1a_feed(fnv1a_feed(fnv1a_init(), prefix), a)
}

#[inline]
fn hash_bigram(a: &[u8], b: &[u8]) -> u64 {
    let h = fnv1a_feed(fnv1a_init(), b"b:");
    let h = fnv1a_feed(h, a);
    let h = fnv1a_feed(h, b"_");
    fnv1a_feed(h, b)
}

#[derive(Debug, Clone, PartialEq)]
pub struct RetrievedTool {
    pub tool_id: ToolId,
    pub score: f32,
    pub normalized_score: f32,
}

#[derive(Debug, Clone, Copy, Default)]
struct PostingSlot {
    key: u64,
    offset: u32,
    len: u16,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct FlatPostingTable {
    slots: Vec<PostingSlot>,
    data: Vec<(u16, f32)>,
    mask: usize,
}

impl FlatPostingTable {
    pub(crate) fn clear(&mut self) {
        self.slots.clear();
        self.data.clear();
        self.mask = 0;
    }

    pub(crate) fn build_from_map(&mut self, map: HashMap<u64, Vec<(u16, f32)>>) {
        self.clear();
        if map.is_empty() {
            return;
        }
        let cap = (map.len() * 2).next_power_of_two().max(16);
        self.slots = vec![PostingSlot::default(); cap];
        self.mask = cap - 1;
        let total_items: usize = map.values().map(Vec::len).sum();
        self.data.reserve(total_items);
        for (key, list) in map {
            if list.is_empty() {
                continue;
            }
            let offset = self.data.len() as u32;
            let len = list.len().min(u16::MAX as usize) as u16;
            self.data.extend_from_slice(&list[..len as usize]);
            let mut idx = (key as usize) & self.mask;
            while self.slots[idx].len != 0 {
                idx = (idx + 1) & self.mask;
            }
            self.slots[idx] = PostingSlot { key, offset, len };
        }
    }

    #[inline]
    pub(crate) fn get(&self, key: u64) -> Option<&[(u16, f32)]> {
        if self.slots.is_empty() {
            return None;
        }
        let mut idx = (key as usize) & self.mask;
        loop {
            let slot = self.slots[idx];
            if slot.len == 0 {
                return None;
            }
            if slot.key == key {
                let start = slot.offset as usize;
                let end = start + slot.len as usize;
                return Some(&self.data[start..end]);
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[derive(Debug, Clone)]
pub struct SchemaRetriever {
    catalog_version: u64,
    doc_ids: Vec<ToolId>,
    postings: FlatPostingTable,
    min_score_threshold: f32,
}

impl Default for SchemaRetriever {
    fn default() -> Self {
        Self::new(1.2)
    }
}

impl SchemaRetriever {
    pub fn new(min_score_threshold: f32) -> Self {
        Self {
            catalog_version: 0,
            doc_ids: Vec::new(),
            postings: FlatPostingTable::default(),
            min_score_threshold,
        }
    }

    pub fn catalog_version(&self) -> u64 {
        self.catalog_version
    }

    pub fn index(&mut self, catalog_version: u64, catalog: &[ToolSpec]) {
        self.catalog_version = catalog_version;
        self.doc_ids.clear();
        self.postings.clear();

        if catalog.is_empty() {
            return;
        }

        let mut doc_freq: HashMap<String, usize> = HashMap::new();
        let mut doc_tfs: Vec<(HashMap<String, f32>, f32)> = Vec::with_capacity(catalog.len());
        let mut total_len = 0.0_f32;

        for spec in catalog {
            let text = tool_spec_text(spec);
            let terms = extract_retrieval_terms(&text);
            let mut tf: HashMap<String, f32> = HashMap::new();
            for term in terms {
                *tf.entry(term).or_insert(0.0) += 1.0;
            }
            for term in tf.keys() {
                *doc_freq.entry(term.clone()).or_insert(0) += 1;
            }
            let doc_len = tf.values().sum::<f32>().max(1.0);
            total_len += doc_len;
            self.doc_ids.push(spec.id.clone());
            doc_tfs.push((tf, doc_len));
        }

        let n = self.doc_ids.len() as f32;
        let avg_doc_len = (total_len / n).max(1.0);
        let mut idf_map: HashMap<String, f32> = HashMap::with_capacity(doc_freq.len());
        for (term, df) in doc_freq {
            let df_f = df as f32;
            let idf = ((n - df_f + 0.5) / (df_f + 0.5) + 1.0).ln();
            idf_map.insert(term, idf.max(0.1));
        }

        const K1: f32 = 1.2;
        const B: f32 = 0.75;
        let mut temp_postings: HashMap<u64, Vec<(u16, f32)>> = HashMap::new();

        for (doc_idx, (tf_map, doc_len)) in doc_tfs.into_iter().enumerate() {
            let Ok(doc_u16) = u16::try_from(doc_idx) else {
                break;
            };
            let len_norm = K1 * (1.0 - B + B * (doc_len / avg_doc_len));
            for (term, tf) in tf_map {
                let idf = idf_map.get(&term).copied().unwrap_or(0.1);
                let bm25 = idf * ((tf * (K1 + 1.0)) / (tf + len_norm));
                let weight = if term.starts_with("w:") {
                    1.6
                } else if term.starts_with("b:") {
                    2.0
                } else {
                    0.30
                };
                let h = fnv1a_feed(fnv1a_init(), term.as_bytes());
                temp_postings
                    .entry(h)
                    .or_default()
                    .push((doc_u16, bm25 * weight));
            }
        }
        self.postings.build_from_map(temp_postings);
    }

    pub fn retrieve(&self, query: &str, top_k: usize) -> Vec<RetrievedTool> {
        self.retrieve_where(query, top_k, |_| true)
    }

    pub(crate) fn retrieve_where(
        &self,
        query: &str,
        top_k: usize,
        allowed: impl Fn(&ToolId) -> bool,
    ) -> Vec<RetrievedTool> {
        if self.doc_ids.is_empty() || top_k == 0 {
            return Vec::new();
        }
        let normalized = normalize_for_match(query);
        self.retrieve_where_normalized(&normalized, top_k, allowed)
    }

    pub(crate) fn retrieve_where_normalized(
        &self,
        normalized: &str,
        top_k: usize,
        allowed: impl Fn(&ToolId) -> bool,
    ) -> Vec<RetrievedTool> {
        let mut words = Vec::with_capacity(16);
        let mut hashes = Vec::with_capacity(64);
        let mut scores = Vec::new();
        let mut scored = Vec::with_capacity(16);
        self.retrieve_where_normalized_into(
            normalized,
            top_k,
            allowed,
            &mut words,
            &mut hashes,
            &mut scores,
            &mut scored,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn retrieve_where_normalized_into<'a>(
        &self,
        normalized: &'a str,
        top_k: usize,
        allowed: impl Fn(&ToolId) -> bool,
        words: &mut Vec<&'a str>,
        hashes: &mut Vec<u64>,
        scores_buf: &mut Vec<f32>,
        scored: &mut Vec<(usize, f32)>,
    ) -> Vec<RetrievedTool> {
        if self.doc_ids.is_empty() || top_k == 0 {
            return Vec::new();
        }
        words.clear();
        for tok in normalized.split(|c: char| !c.is_alphanumeric()) {
            if tok.len() >= 2 && !is_retrieval_stopword(tok) {
                words.push(tok);
            }
        }
        if words.is_empty() {
            return Vec::new();
        }

        hashes.clear();
        for &word in words.iter() {
            hashes.push(hash_prefixed(b"w:", word.as_bytes()));
            let stem = stem_token(word);
            if stem != word && stem.len() >= 2 {
                hashes.push(hash_prefixed(b"w:", stem.as_bytes()));
            }
            if word.is_ascii() {
                let bytes = word.as_bytes();
                for (n, prefix) in [(3usize, &b"c3:"[..]), (4, &b"c4:"[..]), (5, &b"c5:"[..])] {
                    if bytes.len() >= n {
                        for win in bytes.windows(n) {
                            hashes.push(hash_prefixed(prefix, win));
                        }
                    }
                }
            } else {
                let chars: Vec<char> = word.chars().collect();
                let mut buf = [0u8; 20];
                for (n, prefix) in [(3usize, &b"c3:"[..]), (4, &b"c4:"[..]), (5, &b"c5:"[..])] {
                    if chars.len() >= n {
                        for win in chars.windows(n) {
                            let mut pos = 0;
                            for &ch in win {
                                let encoded = ch.encode_utf8(&mut buf[pos..]);
                                pos += encoded.len();
                            }
                            hashes.push(hash_prefixed(prefix, &buf[..pos]));
                        }
                    }
                }
            }
        }
        for pair in words.windows(2) {
            hashes.push(hash_bigram(pair[0].as_bytes(), pair[1].as_bytes()));
        }

        hashes.sort_unstable();

        let n_docs = self.doc_ids.len();
        scores_buf.clear();
        scores_buf.resize(n_docs, 0.0);

        let mut i = 0;
        while i < hashes.len() {
            let h = hashes[i];
            let mut count = 1u32;
            while i + (count as usize) < hashes.len() && hashes[i + (count as usize)] == h {
                count += 1;
            }
            i += count as usize;
            if let Some(list) = self.postings.get(h) {
                let q_weight = (count as f32).min(3.0);
                for &(doc_idx, pre_score) in list {
                    let idx = doc_idx as usize;
                    if idx < scores_buf.len() {
                        scores_buf[idx] += pre_score * q_weight;
                    }
                }
            }
        }

        scored.clear();
        for (idx, &score) in scores_buf.iter().enumerate() {
            if score >= self.min_score_threshold && allowed(&self.doc_ids[idx]) {
                scored.push((idx, score));
            }
        }

        if scored.is_empty() {
            return Vec::new();
        }

        scored.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| self.doc_ids[a.0].cmp(&self.doc_ids[b.0]))
        });
        scored.truncate(top_k);

        let max_score = scored[0].1.max(self.min_score_threshold);
        scored
            .iter()
            .map(|&(idx, score)| {
                let normalized_score = (score / (max_score + 3.5)).clamp(0.0, 0.95);
                RetrievedTool {
                    tool_id: self.doc_ids[idx].clone(),
                    score,
                    normalized_score,
                }
            })
            .collect()
    }
}

fn tool_spec_text(spec: &ToolSpec) -> String {
    let mut parts = Vec::new();
    let id_clean = spec.id.as_str().replace(['.', '_', '-'], " ");
    let name_clean = spec.name.replace(['.', '_', '-'], " ");
    parts.push(id_clean.clone());
    parts.push(id_clean);
    parts.push(name_clean);
    parts.push(spec.description.clone());
    collect_schema_text(&spec.schema.input_schema, &mut parts);
    parts.join(" ")
}

fn collect_schema_text(schema: &Value, out: &mut Vec<String>) {
    if let Some(props) = schema.get("properties").and_then(Value::as_object) {
        for (name, prop) in props {
            out.push(name.replace(['_', '-'], " "));
            if let Some(desc) = prop.get("description").and_then(Value::as_str) {
                out.push(desc.to_owned());
            }
            if let Some(enum_vals) = prop.get("enum").and_then(Value::as_array) {
                for val in enum_vals {
                    if let Some(s) = val.as_str() {
                        out.push(s.replace(['_', '-'], " "));
                    }
                }
            }
        }
    }
}

fn stem_token(word: &str) -> &str {
    if word.len() >= 5
        && let Some(stem) = word.strip_suffix("ies")
    {
        return stem;
    }
    if word.len() >= 6
        && let Some(stem) = word.strip_suffix("ing")
    {
        return stem;
    }
    if word.len() >= 5
        && (word.ends_with("shes")
            || word.ends_with("ches")
            || word.ends_with("xes")
            || word.ends_with("ses")
            || word.ends_with("zes"))
        && let Some(stem) = word.strip_suffix("es")
    {
        return stem;
    }
    if word.len() >= 4
        && !word.ends_with("ss")
        && let Some(stem) = word.strip_suffix('s')
    {
        return stem;
    }
    word
}

pub fn extract_retrieval_terms(input: &str) -> Vec<String> {
    let normalized = normalize_for_match(input);
    let words: Vec<&str> = tokenize_words(&normalized)
        .into_iter()
        .filter(|w| w.len() >= 2 && !RETRIEVAL_STOPWORDS.contains(w))
        .collect();
    let mut terms = Vec::with_capacity(words.len() * 5);

    for &word in &words {
        terms.push(format!("w:{word}"));
        let stem = stem_token(word);
        if stem != word && stem.len() >= 2 {
            terms.push(format!("w:{stem}"));
        }
        let chars: Vec<char> = word.chars().collect();
        for n in 3..=5 {
            if chars.len() >= n {
                for win in chars.windows(n) {
                    let gram: String = win.iter().collect();
                    terms.push(format!("c{n}:{gram}"));
                }
            }
        }
    }

    for pair in words.windows(2) {
        terms.push(format!("b:{}_{}", pair[0], pair[1]));
    }

    terms
}
