use super::*;

impl CompositionalTokenizer {
    pub(super) fn add_entry(&mut self, entry: &Entry) {
        let mut node_idx = 0usize;
        for token_id in &entry.token_ids {
            let child_idx = if let Some(idx) = self.trie_nodes[node_idx].children.get(token_id) {
                *idx
            } else {
                let idx = self.trie_nodes.len();
                self.trie_nodes.push(TrieNode::default());
                self.trie_nodes[node_idx].children.insert(*token_id, idx);
                idx
            };
            node_idx = child_idx;
        }
        self.trie_nodes[node_idx].value = Some(EntryValue {
            consumed_len: entry.token_ids.len(),
            base_ids: entry.base_ids.clone(),
            modifier_rows: entry.modifier_rows.clone(),
        });
        self.max_sequence_len = self.max_sequence_len.max(entry.token_ids.len());
    }

    pub(super) fn add_reverse_entry(&mut self, entry: &ReverseEntry) {
        let mut node_idx = 0usize;
        for (base_id, modifier_row) in entry.base_ids.iter().zip(entry.modifier_rows.iter()) {
            let key = ReverseKey {
                token_id: *base_id,
                modifier_row: modifier_row.clone(),
            };
            let child_idx = if let Some(idx) = self.reverse_trie_nodes[node_idx].children.get(&key)
            {
                *idx
            } else {
                let idx = self.reverse_trie_nodes.len();
                self.reverse_trie_nodes.push(ReverseTrieNode::default());
                self.reverse_trie_nodes[node_idx].children.insert(key, idx);
                idx
            };
            node_idx = child_idx;
        }
        self.reverse_trie_nodes[node_idx].value = Some(ReverseEntryValue {
            consumed_len: entry.base_ids.len(),
            base_ids: entry.base_ids.clone(),
            modifier_rows: entry.modifier_rows.clone(),
            surface: entry.surface.clone(),
        });
        self.max_reverse_sequence_len = self.max_reverse_sequence_len.max(entry.base_ids.len());
    }

    pub(super) fn group_idx(&self, group_name: &str) -> Option<usize> {
        self.runtime.group_indices.get(group_name).copied()
    }

    pub(super) fn empty_modifier(&self) -> Vec<u16> {
        self.default_modifier.clone()
    }

    // Whether a word continues across a token boundary is decided by the characters at the boundary, not by
    // whether a token has a word character anywhere: "-known" (in "well-known"), ".com" and "(foo" start a new word.
    // A word character is an ASCII letter or digit, "_", or any non-ASCII non-whitespace character (the Rust and
    // Python Unicode tables differ on combining marks such as vowel signs, so both runtimes use this rule). UTF-8
    // byte pieces keep `has_word_char`.
    fn boundary_char_is_word(&self, token_id: u32, first: bool) -> bool {
        let meta = self.token_meta_ref(token_id);
        if meta.is_byte_fallback {
            return meta.has_word_char;
        }
        let text = meta.token_text.trim_start_matches([' ', '\u{120}', '\u{2581}']);
        let ch = if first { text.chars().next() } else { text.chars().last() };
        ch.map(|c| c.is_ascii_alphanumeric() || c == '_' || (!c.is_ascii() && !c.is_whitespace()))
            .unwrap_or(false)
    }

    pub(super) fn token_starts_with_word_char(&self, token_id: u32) -> bool {
        self.boundary_char_is_word(token_id, true)
    }

    pub(super) fn token_ends_with_word_char(&self, token_id: u32) -> bool {
        self.boundary_char_is_word(token_id, false)
    }

    // CoBPE modifiers belong on base tokens. An output token that is a surface variant of another base (its own
    // one-token entry maps it to a different single base: " m" = "m" + space, ")," = ")" + ",") is emitted as that
    // base, with the entry's row and the row built so far merged group by group. A conflict keeps the token, and so
    // does any change to its decode (function-word markers such as " the" = "the" + det_the decode doubled).
    pub(super) fn canonical_single(&self, token_id: u32, row: Vec<u16>) -> (u32, Vec<u16>) {
        let Some(&child) = self.trie_nodes[0].children.get(&token_id) else {
            return (token_id, row);
        };
        let Some(entry) = self.trie_nodes[child].value.as_ref() else {
            return (token_id, row);
        };
        if entry.consumed_len != 1 || entry.base_ids.len() != 1 {
            return (token_id, row);
        }
        if entry.base_ids[0] == token_id {
            return self.canonical_marker(token_id, &entry.modifier_rows[0], row);
        }
        let entry_row = &entry.modifier_rows[0];
        let mut merged = entry_row.clone();
        for g in 0..row.len().min(merged.len()) {
            if row[g] == self.default_modifier[g] || row[g] == entry_row[g] {
                continue;
            }
            if entry_row[g] != self.default_modifier[g] {
                return (token_id, row);
            }
            merged[g] = row[g];
        }
        let before = self.reconstruct_surface_impl(&[token_id], &[row.clone()]).ok();
        let after = self.reconstruct_surface_impl(&entry.base_ids, &[merged.clone()]).ok();
        if before.is_some() && before == after {
            (entry.base_ids[0], merged)
        } else {
            (token_id, row)
        }
    }

    // A function-word marker (" a" = " a" + det_a, " to" = " to" + prep_to: its base is itself, read as a group for the
    // next word) emitted on its own, where no word follows to take it ("go to.", "and the."), is emitted as the plain
    // word: the token's text without its leading space, as one token, with the space in `space_prefix`. Only when the
    // decode is unchanged.
    fn canonical_marker(&self, token_id: u32, entry_row: &[u16], row: Vec<u16>) -> (u32, Vec<u16>) {
        let is_marker = entry_row.iter().enumerate().any(|(g, v)| *v != self.default_modifier[g])
            && entry_row.iter().enumerate().all(|(g, v)| {
                *v == self.default_modifier[g]
                    || STRIP_NONLEXICAL_GROUPS.iter().any(|name| self.group_idx(name) == Some(g))
            });
        let meta = self.token_meta_ref(token_id);
        let Some(space_idx) = self.group_idx("space_prefix") else {
            return (token_id, row);
        };
        if !is_marker || !meta.has_space_prefix || meta.is_byte_fallback {
            return (token_id, row);
        }
        let Some(plain) = meta.token_text.strip_prefix(' ').and_then(|t| self.encode_segment(t)) else {
            return (token_id, row);
        };
        if plain.len() != 1 || plain[0] == token_id {
            return (token_id, row);
        }
        let mut new_row = row.clone();
        new_row[space_idx] = 1;
        let before = self.reconstruct_surface_impl(&[token_id], &[row.clone()]).ok();
        let after = self.reconstruct_surface_impl(&plain, &[new_row.clone()]).ok();
        if before.is_some() && before == after {
            (plain[0], new_row)
        } else {
            (token_id, row)
        }
    }

    // One meaning of `space_prefix` for every base. A base that is a space-led token (" saw", when "saw" alone is not
    // one token) decodes with its space by default and needs "remove_space_prefix" to drop it, while a plain base
    // ("went") decodes without one by default. Outside the runtime the group says only whether the position's text
    // starts with a space: on a space-led base whose own space starts the text, the encoder writes "with" for its
    // default and the default for "remove", and the decoder reads them back. Inside, everything stays as it was.
    fn space_codes(&self) -> Option<(usize, u16, u16, u16)> {
        let idx = self.group_idx("space_prefix")?;
        let values = self.group_value_names.get("space_prefix")?;
        let with = values.iter().position(|v| v == "with_space_prefix")? as u16;
        let remove = values.iter().position(|v| v == "remove_space_prefix")? as u16;
        Some((idx, self.default_modifier[idx], with, remove))
    }

    // the base's own space starts the text when the group has its default value (not so after a function word or a
    // prefix mark: "the userName", "/interpolate", where the group already says whether the text starts with a space)
    fn space_led_base(&self, token_id: u32, row: &[u16], idx: usize) -> bool {
        let meta = self.token_meta_ref(token_id);
        if !meta.has_space_prefix || meta.is_whitespace_only {
            return false;
        }
        let mut probe = row.to_vec();
        probe[idx] = self.default_modifier[idx];
        matches!(self.reconstruct_surface_impl(&[token_id], &[probe]), Ok(s) if s.starts_with(' '))
    }

    pub(super) fn uniform_space_out(&self, ids: &[u32], rows: &mut [Vec<u16>]) {
        let Some((idx, default, with, remove)) = self.space_codes() else { return };
        for (id, row) in ids.iter().zip(rows.iter_mut()) {
            if idx >= row.len() {
                continue;
            }
            if self.space_led_base(*id, row, idx) {
                if row[idx] == default {
                    row[idx] = with;
                } else if row[idx] == remove {
                    row[idx] = default;
                }
            } else if row[idx] == remove {
                // a "remove" that changes nothing (a capitalized space-led base already drops its space) is the default
                let mut probe = row.clone();
                probe[idx] = default;
                if self.reconstruct_surface_impl(&[*id], &[probe.clone()]).ok() == self.reconstruct_surface_impl(&[*id], &[row.clone()]).ok() {
                    row[idx] = default;
                }
            }
        }
    }

    pub(super) fn uniform_space_in(&self, ids: &[u32], rows: &[Vec<u16>]) -> Vec<Vec<u16>> {
        let mut rows = rows.to_vec();
        let Some((idx, default, _with, remove)) = self.space_codes() else { return rows };
        for (id, row) in ids.iter().zip(rows.iter_mut()) {
            if idx < row.len() && row[idx] == default && self.space_led_base(*id, row, idx) {
                row[idx] = remove;
            }
        }
        rows
    }

    // the encoder and decoder as Python sees them (`uniform_space_out` / `uniform_space_in` around the core)
    pub(super) fn process_ids_api(&self, raw_ids: &[u32]) -> (Vec<u32>, Vec<Vec<u16>>) {
        let (ids, mut rows) = self.process_ids_impl(raw_ids);
        self.uniform_space_out(&ids, &mut rows);
        (ids, rows)
    }

    pub(super) fn reconstruct_surface_api(&self, token_ids: &[u32], modifier_rows: &[Vec<u16>]) -> PyResult<String> {
        let rows = self.uniform_space_in(token_ids, modifier_rows);
        self.reconstruct_surface_impl(token_ids, &rows)
    }

    pub(super) fn token_meta_ref(&self, token_id: u32) -> &TokenMeta {
        self.token_meta
            .get(token_id as usize)
            .unwrap_or(&self.token_meta[0])
    }

    pub(super) fn raw_span_has_byte_fallback(
        &self,
        raw_ids: &[u32],
        start_idx: usize,
        consumed_len: usize,
    ) -> bool {
        let end_idx = usize::min(start_idx + consumed_len, raw_ids.len());
        raw_ids[start_idx..end_idx]
            .iter()
            .any(|token_id| self.token_meta_ref(*token_id).is_byte_fallback)
    }

    pub(super) fn base_bpe_token_bytes(&self, token_id: u32) -> Option<&[u8]> {
        self.base_bpe
            .id_to_token_bytes
            .get(token_id as usize)
            .and_then(|opt| opt.as_deref())
    }

    pub(super) fn decode_token_bytes(&self, token_ids: &[u32]) -> Option<String> {
        let mut bytes = Vec::new();
        for token_id in token_ids {
            bytes.extend_from_slice(self.base_bpe_token_bytes(*token_id)?);
        }
        std::str::from_utf8(&bytes)
            .ok()
            .map(|text| text.to_string())
    }

    pub(super) fn byte_component_end(&self, token_ids: &[u32], start_idx: usize) -> usize {
        if start_idx >= token_ids.len() {
            return start_idx;
        }
        let Some(first_bytes) = self.base_bpe_token_bytes(token_ids[start_idx]) else {
            return start_idx + 1;
        };
        if std::str::from_utf8(first_bytes).is_ok() {
            return start_idx + 1;
        }
        let mut pending = Vec::new();
        for (end_idx, token_id) in token_ids.iter().enumerate().skip(start_idx) {
            let Some(token_bytes) = self.base_bpe_token_bytes(*token_id) else {
                break;
            };
            pending.extend_from_slice(token_bytes);
            if std::str::from_utf8(&pending).is_ok() {
                return end_idx + 1;
            }
        }
        start_idx + 1
    }

    pub(super) fn byte_component_has_word_char(&self, token_ids: &[u32], start_idx: usize) -> bool {
        let end_idx = self.byte_component_end(token_ids, start_idx);
        self.decode_token_bytes(&token_ids[start_idx..end_idx])
            .map(|text| {
                text.chars()
                    .any(|ch| ch.is_alphanumeric() || ch.is_alphabetic())
            })
            .unwrap_or(false)
    }

    pub(super) fn raw_position_has_word_char(&self, raw_ids: &[u32], idx: usize) -> bool {
        if idx >= raw_ids.len() {
            return false;
        }
        let meta = self.token_meta_ref(raw_ids[idx]);
        if meta.has_word_char {
            return true;
        }
        meta.is_byte_fallback && self.byte_component_has_word_char(raw_ids, idx)
    }

    pub(super) fn modifier_utf8_delta(&self, modifiers: &[u16]) -> Option<usize> {
        for (group_idx, value) in modifiers.iter().enumerate() {
            if *value == self.default_modifier[group_idx] {
                continue;
            }
            let group_name = self.group_names.get(group_idx)?;
            match group_name.as_str() {
                "space_prefix"
                | "base_capitalization"
                | "determiners"
                | "pronouns"
                | "article_det"
                | "articles"
                | "article_capitalization"
                | "article_space_prefix"
                | "prepositions"
                | "postpositions"
                | "prep_capitalization"
                | "prep_space_prefix"
                | "prefix_punctuation"
                | "suffix_punctuation" => {}
                _ => return None,
            }
        }

        let mut delta = 0usize;
        if self.space_setting(modifiers, "space_prefix") {
            delta += 1;
        }
        if let Some(value) = self.literal_from_group(modifiers, "prepositions", &["prep_"]) {
            delta += value.len() + 1;
        }
        let determiner = self
            .literal_from_group(modifiers, "determiners", &["det_", "article_"])
            .or_else(|| self.literal_from_group(modifiers, "article_det", &["det_", "article_"]))
            .or_else(|| self.literal_from_group(modifiers, "articles", &["article_", "det_"]));
        if let Some(value) = self.literal_from_group(modifiers, "pronouns", &["pron_"]) {
            delta += value.len() + 1;
        }
        if let Some(value) = determiner {
            delta += value.len() + 1;
        }
        if let Some(value) = self.literal_from_group(modifiers, "postpositions", &["postp_"]) {
            delta += value.len() + 1;
        }
        if let Some(value) =
            self.literal_from_group(modifiers, "prefix_punctuation", &["punct_prefix_"])
        {
            delta += value.len();
        }
        if let Some(value) =
            self.literal_from_group(modifiers, "suffix_punctuation", &["punct_suffix_"])
        {
            delta += value.len();
        }
        Some(delta)
    }

    pub(super) fn base_bpe_vocab_token(&self, token_id: u32) -> Option<String> {
        self.base_bpe_token_bytes(token_id).map(bytes_to_latin1)
    }

    pub(super) fn base_bpe_decoded_token(&self, token_id: u32) -> Option<String> {
        if let Ok(text) = self.base_bpe.core.decode(&[token_id]) {
            return Some(text);
        }
        self.base_bpe
            .core
            .decode_bytes(&[token_id])
            .ok()
            .map(|bytes| decode_utf8_lossy(&bytes))
    }

    pub(super) fn decode_ids(&self, ids: &[u32]) -> String {
        if let Ok(text) = self.base_bpe.core.decode(ids) {
            return text;
        }
        self.base_bpe
            .core
            .decode_bytes(ids)
            .map(|bytes| decode_utf8_lossy(&bytes))
            .unwrap_or_default()
    }

    pub(super) fn decode_single(&self, token_id: u32) -> String {
        self.decode_ids(&[token_id])
    }

    pub(super) fn encode_segment(&self, text: &str) -> Option<Vec<u32>> {
        Some(self.base_bpe.core.encode_ordinary(text))
    }

    pub(super) fn longest_reverse_match(
        &self,
        token_ids: &[u32],
        modifier_rows: &[Vec<u16>],
        start_idx: usize,
    ) -> Option<ReverseEntryValue> {
        let mut node_idx = 0usize;
        let mut best: Option<ReverseEntryValue> = None;
        let stop = usize::min(start_idx + self.max_reverse_sequence_len, token_ids.len());
        for pos in start_idx..stop {
            let key = ReverseKey {
                token_id: token_ids[pos],
                modifier_row: modifier_rows[pos].clone(),
            };
            let child_idx = match self.reverse_trie_nodes[node_idx].children.get(&key) {
                Some(idx) => *idx,
                None => break,
            };
            node_idx = child_idx;
            if let Some(value) = self.reverse_trie_nodes[node_idx].value.clone() {
                best = Some(value);
            }
        }
        best
    }

    pub(super) fn value_name(&self, group_name: &str, value: u16) -> Option<String> {
        self.group_value_names
            .get(group_name)
            .and_then(|names| names.get(value as usize))
            .cloned()
    }

    pub(super) fn suffix_literal_matches_raw(
        &self,
        token_id: u32,
        transform: &LiteralTransform,
    ) -> bool {
        let Some(value_name) = self.value_name(&transform.group_name, transform.rel_idx as u16)
        else {
            return false;
        };
        let Some(literal) = value_name.strip_prefix("punct_suffix_") else {
            return false;
        };
        self.decode_single(token_id)
            .trim_start_matches([' ', 'Ġ', '▁'])
            == literal
    }

    pub(super) fn literal_from_group(
        &self,
        modifiers: &[u16],
        group_name: &str,
        prefixes: &[&str],
    ) -> Option<String> {
        let group_idx = self.group_idx(group_name)?;
        let value = *modifiers.get(group_idx)?;
        if value == self.default_modifier[group_idx] {
            return None;
        }
        let value_name = self.value_name(group_name, value)?;
        for prefix in prefixes {
            if let Some(stripped) = value_name.strip_prefix(prefix) {
                return Some(stripped.to_string());
            }
        }
        None
    }

    pub(super) fn space_setting(&self, modifiers: &[u16], group_name: &str) -> bool {
        let Some(group_idx) = self.group_idx(group_name) else {
            return false;
        };
        let value = modifiers[group_idx];
        if value == self.default_modifier[group_idx] {
            return false;
        }
        let value_name = self
            .value_name(group_name, value)
            .unwrap_or_default()
            .to_lowercase();
        if value_name.starts_with("with_") || value_name.starts_with("add_") {
            return true;
        }
        if value_name.starts_with("remove_")
            || value_name.starts_with("lower_")
            || value_name.starts_with("no_")
            || value_name.starts_with("na_")
            || value_name.starts_with("none")
        {
            return false;
        }
        value == 1
    }

    pub(super) fn build_base_bpe_runtime(config: &BaseBpeConfig) -> PyResult<BaseBpeRuntime> {
        if config.pattern.is_empty() || config.mergeable_ranks.is_empty() {
            return Err(PyValueError::new_err(
                "base_bpe requires a pattern and mergeable_ranks",
            ));
        }
        let mut encoder: FxHashMap<Vec<u8>, u32> = FxHashMap::default();
        let mut special_tokens: FxHashMap<String, u32> = FxHashMap::default();
        let mut max_token_id = 0usize;
        let mut id_to_token_bytes: Vec<Option<Vec<u8>>> = Vec::new();

        for entry in &config.mergeable_ranks {
            let token_bytes = latin1_to_bytes(&entry.token).ok_or_else(|| {
                PyValueError::new_err("base_bpe mergeable_ranks contains non-latin1 token text")
            })?;
            let token_id = entry.rank as usize;
            if token_id >= id_to_token_bytes.len() {
                id_to_token_bytes.resize(token_id + 1, None);
            }
            id_to_token_bytes[token_id] = Some(token_bytes.clone());
            encoder.insert(token_bytes, entry.rank);
            max_token_id = max_token_id.max(token_id);
        }

        for (token, token_id) in &config.special_tokens {
            special_tokens.insert(token.clone(), *token_id);
            let token_id_usize = *token_id as usize;
            if token_id_usize >= id_to_token_bytes.len() {
                id_to_token_bytes.resize(token_id_usize + 1, None);
            }
            id_to_token_bytes[token_id_usize] = Some(token.as_bytes().to_vec());
            max_token_id = max_token_id.max(token_id_usize);
        }

        if id_to_token_bytes.len() <= max_token_id {
            id_to_token_bytes.resize(max_token_id + 1, None);
        }

        let core = CoreBPE::new(encoder, special_tokens, &config.pattern)
            .map_err(|e| PyValueError::new_err(format!("Failed to build base_bpe runtime: {e}")))?;
        Ok(BaseBpeRuntime {
            core,
            id_to_token_bytes,
        })
    }

    pub(super) fn build_token_meta_table_from_base_bpe(
        base_bpe: &BaseBpeRuntime,
        runtime: &RuntimeConfig,
        explicit: &[TokenMeta],
    ) -> Vec<TokenMeta> {
        if !explicit.is_empty() {
            return explicit.to_vec();
        }
        let det_map = runtime.literal_maps.get("determiners");
        let pronoun_map = runtime.literal_maps.get("pronouns");
        let prep_map = runtime.literal_maps.get("prepositions");
        let postp_map = runtime.literal_maps.get("postpositions");
        let prefix_map = runtime.literal_maps.get("prefix_punctuation");
        let suffix_map = runtime.literal_maps.get("suffix_punctuation");

        base_bpe
            .id_to_token_bytes
            .iter()
            .enumerate()
            .map(|(token_id, maybe_vocab_bytes)| {
                let vocab_bytes = maybe_vocab_bytes.clone().unwrap_or_default();
                let is_byte_fallback =
                    !vocab_bytes.is_empty() && std::str::from_utf8(&vocab_bytes).is_err();
                let vocab_token = bytes_to_latin1(&vocab_bytes);
                let decoded_token = if let Ok(text) = base_bpe.core.decode(&[token_id as u32]) {
                    text
                } else if let Ok(bytes) = base_bpe.core.decode_bytes(&[token_id as u32]) {
                    decode_utf8_lossy(&bytes)
                } else {
                    String::new()
                };
                let surface_text = if decoded_token.is_empty() {
                    vocab_token.as_str()
                } else {
                    decoded_token.as_str()
                };
                let canonical_surface = if is_byte_fallback {
                    String::new()
                } else {
                    surface_text
                        .trim_start_matches([' ', 'Ġ', '▁'])
                        .to_lowercase()
                };
                let stripped = surface_text.trim_start_matches([' ', 'Ġ', '▁']);
                let has_space_prefix =
                    vocab_bytes.first().copied() == Some(b' ') || surface_text.starts_with(' ');
                TokenMeta {
                    token_text: surface_text.to_string(),
                    canonical_surface: canonical_surface.clone(),
                    has_space_prefix,
                    has_word_char: !is_byte_fallback
                        && stripped.chars().any(|ch| ch.is_alphanumeric()),
                    is_whitespace_only: surface_text.trim().is_empty(),
                    is_single_ascii_space: vocab_bytes == [b' '] || surface_text == " ",
                    is_byte_fallback,
                    is_base_cap_representable: !is_byte_fallback
                        && is_base_cap_representable_surface(surface_text),
                    determiner: if is_byte_fallback {
                        None
                    } else {
                        det_map.and_then(|m| m.get(&canonical_surface)).cloned()
                    },
                    pronoun: if is_byte_fallback {
                        None
                    } else {
                        pronoun_map.and_then(|m| m.get(&canonical_surface)).cloned()
                    },
                    preposition: if is_byte_fallback {
                        None
                    } else {
                        prep_map.and_then(|m| m.get(&canonical_surface)).cloned()
                    },
                    postposition: if is_byte_fallback {
                        None
                    } else {
                        postp_map.and_then(|m| m.get(&canonical_surface)).cloned()
                    },
                    prefix_punctuation: if is_byte_fallback {
                        None
                    } else {
                        prefix_map.and_then(|m| m.get(&canonical_surface)).cloned()
                    },
                    suffix_punctuation: if is_byte_fallback {
                        None
                    } else {
                        suffix_map.and_then(|m| m.get(&canonical_surface)).cloned()
                    },
                }
            })
            .collect()
    }
}
