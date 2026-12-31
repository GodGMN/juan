use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{fs, path::Path, sync::OnceLock};
use tiktoken_rs::CoreBPE;

const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const PREFIX: &str = "<|im_start|>system\nRead the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.<|im_end|>\n<|im_start|>user\nSTATE:\n";
const SUFFIX: &str =
    "\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:";
static TOKENIZER: OnceLock<CoreBPE> = OnceLock::new();

fn tokenizer(dir: &Path) -> Option<CoreBPE> {
    let file = fs::read_to_string(dir.join("tiktoken.model")).ok()?;
    let ranks = file
        .lines()
        .map(|line| {
            let (key, rank) = line.split_once(' ')?;
            Some((STANDARD.decode(key).ok()?, rank.parse().ok()?))
        })
        .collect::<Option<_>>()?;
    let cfg: Value =
        serde_json::from_slice(&fs::read(dir.join("tokenizer_config.json")).ok()?).ok()?;
    let special = (248044..248320)
        .map(|id| {
            let name = cfg["added_tokens_decoder"][id.to_string()]["content"]
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
            (name, id)
        })
        .collect();
    CoreBPE::new(ranks, special, PATTERN).ok()
}

fn render(v: &Value) -> String {
    if let Some(s) = v.as_str() {
        return s.to_owned();
    }
    canonical_json(v)
}

// Python json.dumps uses a signed exponent of at least two digits.
fn canonical_json(v: &Value) -> String {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<_> = map.keys().collect();
            keys.sort_unstable();
            let pairs: Vec<_> = keys
                .into_iter()
                .map(|k| format!("{}:{}", json!(k), canonical_json(&map[k])))
                .collect();
            format!("{{{}}}", pairs.join(","))
        }
        Value::Array(values) => format!(
            "[{}]",
            values
                .iter()
                .map(canonical_json)
                .collect::<Vec<_>>()
                .join(",")
        ),
        Value::Number(x) if x.is_f64() => {
            let number = format!("{:?}", x.as_f64().unwrap());
            if let Some((mantissa, exponent)) = number.split_once('e') {
                return format!("{mantissa}e{:+03}", exponent.parse::<i32>().unwrap());
            }
            number
        }
        _ => v.to_string(),
    }
}

struct Record {
    ids: Vec<u32>,
    fields: Vec<[i64; 5]>,
    options: Vec<[i64; 3]>,
    keys: Vec<String>,
}

fn criteria(q: &Value) -> Option<(i64, Vec<(String, Value)>)> {
    let c = &q["criteria"];
    match q["type"].as_str()? {
        "noul" if c.is_null() || c.is_object() => Some((
            0,
            vec![
                (
                    "true".into(),
                    c.get("true")
                        .cloned()
                        .unwrap_or(json!("The proposition is true or the answer is yes.")),
                ),
                (
                    "false".into(),
                    c.get("false")
                        .cloned()
                        .unwrap_or(json!("The proposition is false or the answer is no.")),
                ),
            ],
        )),
        "choice" => {
            let mut items: Vec<_> = c.as_object()?.clone().into_iter().collect();
            items.sort_by(|a, b| a.0.cmp(&b.0));
            Some((1, items))
        }
        "score" => Some((
            2,
            c.as_array()?
                .iter()
                .enumerate()
                .map(|(i, v)| (i.to_string(), v.clone()))
                .collect(),
        )),
        _ => None,
    }
}

fn encode(t: &CoreBPE, req: &Value, limit: usize, max_questions: usize) -> Option<Record> {
    let questions = req.get("questions")?.as_object()?;
    if questions.is_empty()
        || questions.len() > max_questions
        || ["assets", "videos"].iter().any(|k| req.get(k).is_some())
    {
        return None;
    }
    let tok = |s: &str| t.encode_with_special_tokens(s);
    let mut schema = tok("\n\nSCHEMA FIELDS:\n");
    let mut fields = vec![];
    let mut options = vec![];
    let mut keys = vec![];
    for (i, (name, q)) in questions.iter().enumerate() {
        let (kind, choices) = criteria(q)?;
        if choices.is_empty() || choices.len() > 255 {
            return None;
        }
        let ty = q["type"].as_str()?;
        schema.extend(tok(&format!(
            "\nFIELD {}\nID: {name}\nTYPE: {ty}\nINSTRUCTION: ",
            i + 1
        )));
        let start = schema.len();
        let instr = &q["instructions"];
        schema.extend(if instr.is_null() || instr == "" {
            tok(name)
        } else {
            tok(&render(instr))
        });
        let end = schema.len();
        if start == end {
            return None;
        }
        schema.extend(tok("\nALLOWED OPTIONS:\n"));
        let first = keys.len();
        for (j, (key, desc)) in choices.into_iter().enumerate() {
            schema.extend(tok(&format!("OPTION {}: ", j + 1)));
            let mut value = json!({"option_id":key});
            if !desc.is_null() {
                value["description"] = desc;
            }
            let a = schema.len();
            schema.extend(tok(&render(&value)));
            options.push([a as i64, schema.len() as i64, i as i64]);
            keys.push(key);
            schema.extend(tok("\n"));
        }
        schema.extend(tok("END FIELD\n"));
        fields.push([
            start as i64,
            end as i64,
            kind,
            first as i64,
            keys.len() as i64,
        ]);
        if schema.len() > limit {
            return None;
        }
    }
    let mut ids = tok(PREFIX);
    if req.get("images").is_some() {
        ids.push(248053);
        ids.extend([248056; 196]);
        ids.push(248054);
        ids.extend(tok("\n"));
    }
    let suffix = tok(SUFFIX);
    let budget = limit.checked_sub(ids.len() + schema.len() + suffix.len())?;
    ids.extend(tok(&render(req.get("state")?)).into_iter().take(budget));
    for r in &mut fields {
        r[0] += ids.len() as i64;
        r[1] += ids.len() as i64;
    }
    for r in &mut options {
        r[0] += ids.len() as i64;
        r[1] += ids.len() as i64;
    }
    ids.extend(schema);
    ids.extend(suffix);
    Some(Record {
        ids,
        fields,
        options,
        keys,
    })
}

fn answer(req: &Value, r: &Record, logits: &[f32]) -> Value {
    let mut answers = json!({});
    let round = |p: f64| (p * 10000.).round_ties_even() / 10000.;
    for ((name, q), row) in req["questions"].as_object().unwrap().iter().zip(&r.fields) {
        let range = row[3] as usize..row[4] as usize;
        let scores = &logits[range.clone()];
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<_> = scores
            .iter()
            .map(|x| (f64::from(*x) - f64::from(max)).exp())
            .collect();
        let sum: f64 = exp.iter().sum();
        let mut probs = json!({});
        let mut legend = json!({});
        let mut score = 0.;
        let keys = &r.keys[range.clone()];
        let best = q["criteria"].as_object().and_then(|original| {
            original
                .keys()
                .find(|k| keys.binary_search(k).is_ok_and(|idx| scores[idx] == max))
        });
        for (j, key) in r.keys[range].iter().enumerate() {
            probs[key] = json!(round(exp[j] / sum));
            if row[2] == 2 {
                legend[key] = q["criteria"][j].clone();
                score += j as f64 * exp[j] / sum;
            }
        }
        answers[name] = match row[2] {
            0 => json!({"type":"noul","noul":probs["true"]}),
            1 => {
                json!({"type":"choice","choice":best,"confidence":round(1./sum),"probabilities":probs})
            }
            _ => {
                json!({"type":"score","score":round(score),"confidence":round(1./sum),"legend":legend,"probabilities":probs})
            }
        };
    }
    json!({"model":req.get("model").cloned().unwrap_or(json!("clef-2")),"answers":answers,
           "usage":{"input_tokens":r.ids.len(),"output_tokens":0}})
}

type Predict = extern "C" fn(
    *const u32,
    usize,
    *const i64,
    usize,
    *const i64,
    usize,
    *mut f32,
    *const u8,
    usize,
) -> i32;

#[no_mangle]
pub extern "C" fn clef_tokenizer_init() -> i32 {
    std::panic::catch_unwind(|| {
        let dir = std::env::var_os("JUAN_CLEF_DIR")?;
        TOKENIZER.set(tokenizer(Path::new(&dir))?).ok()?;
        Some(0)
    })
    .ok()
    .flatten()
    .unwrap_or(-1)
}

/// # Safety
/// The caller supplies n readable input bytes and cap writable output bytes.
/// The callback must fill one logit per option synchronously and retain no pointers.
#[no_mangle]
pub unsafe extern "C" fn clef_request(
    input: *const u8,
    n: usize,
    out: *mut u8,
    cap: usize,
    limit: usize,
    max_questions: usize,
    predict: Predict,
) -> i32 {
    std::panic::catch_unwind(|| {
        let body = std::slice::from_raw_parts(input, n);
        let Ok(req) = serde_json::from_slice::<Value>(body) else {
            return -1;
        };
        if let Some(m) = req.get("model") {
            if !matches!(
                m.as_str(),
                Some("clef-2" | "Cloudflare/clef-2" | "jev-latest")
            ) {
                return -1;
            }
        }
        let image = match req.get("images") {
            None => "",
            Some(Value::Array(items)) if items.len() == 1 => {
                let Some(data) = items[0].as_str() else {
                    return -1;
                };
                if data.is_empty() || std::env::var_os("JUAN_VISION").is_none() {
                    return -1;
                }
                data
            }
            _ => return -1,
        };
        let Some(r) = encode(TOKENIZER.get().unwrap(), &req, limit, max_questions) else {
            return -1;
        };
        let mut logits = vec![0f32; r.keys.len()];
        let status = predict(
            r.ids.as_ptr(),
            r.ids.len(),
            r.fields.as_ptr().cast(),
            r.fields.len(),
            r.options.as_ptr().cast(),
            r.options.len(),
            logits.as_mut_ptr(),
            image.as_ptr(),
            image.len(),
        );
        if status == 1 {
            return -1;
        }
        if status != 0 || logits.iter().any(|x| !x.is_finite()) {
            return -2;
        }
        let result = answer(&req, &r, &logits).to_string();
        if result.len() > cap {
            return -3;
        }
        std::ptr::copy_nonoverlapping(result.as_ptr(), out, result.len());
        result.len() as i32
    })
    .unwrap_or(-2)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn canonical_nested_state() {
        let v = json!({"z":[1e-6,1e16], "a":{"z":null,"b":"á\n"}});
        assert_eq!(
            render(&v),
            r#"{"a":{"b":"á\n","z":null},"z":[1e-06,1e+16]}"#
        );
        assert_eq!(render(&json!("raw")), "raw");
    }

    #[test]
    fn choice_ties_follow_request_order() {
        let req =
            json!({"questions":{"x":{"type":"choice","criteria":{"z":"first","a":"second"}}}});
        let r = Record {
            ids: vec![0],
            fields: vec![[0, 1, 1, 0, 2]],
            options: vec![],
            keys: vec!["a".into(), "z".into()],
        };
        assert_eq!(answer(&req, &r, &[1., 1.])["answers"]["x"]["choice"], "z");
    }
}
