use std::collections::{BTreeMap, HashSet};

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Task {
    Choice,
    Noul,
    Score,
}

#[derive(Clone, Debug, Deserialize)]
pub struct Question {
    #[serde(alias = "type")]
    pub task: Task,
    #[serde(default = "default_id")]
    pub question_id: String,
    #[serde(alias = "instructions")]
    pub question: String,
    #[serde(alias = "range")]
    pub criteria: Option<Value>,
    pub score_values: Option<Vec<f64>>,
}

fn default_id() -> String {
    "q1".into()
}

#[derive(Debug, Serialize)]
pub struct Response {
    pub model: &'static str,
    pub answers: BTreeMap<String, Answer>,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "lowercase")]
pub enum Answer {
    Noul {
        noul: f32,
    },
    Choice {
        choice: String,
        probabilities: BTreeMap<String, f32>,
    },
    Score {
        score: f64,
        legend: BTreeMap<usize, String>,
        probabilities: BTreeMap<usize, f32>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mapped_score: Option<f64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        score_mapping: Option<Value>,
    },
}

pub(super) struct Prompt {
    pub text: String,
    pub task: Task,
    pub labels: Vec<String>,
    pub id: String,
    values: Option<Vec<f64>>,
}

impl Question {
    pub fn vad() -> Self {
        Self {
            task: Task::Noul,
            question_id: "vad".into(),
            question: "Is human speech active now?".into(),
            criteria: None,
            score_values: None,
        }
    }

    /// The upstream clip-level question. Streaming use is experimental.
    pub fn turn_completion() -> Self {
        Self {
            task: Task::Noul,
            question_id: "turn_completion".into(),
            question: "Has the speaker finished their current conversational turn by the end of this audio?".into(),
            criteria: Some(json!({
                "true": "The speaker has finished their turn.",
                "false": "The speaker has not finished their turn."
            })),
            score_values: None,
        }
    }

    /// Experimental question about the near-end channel during playback.
    /// The caller must know whether the assistant is actually speaking.
    pub fn barge_in() -> Self {
        Self {
            task: Task::Noul,
            question_id: "barge_in".into(),
            question: "While the assistant is speaking, is the user trying to interrupt or take the floor now?".into(),
            criteria: Some(json!({
                "true": "The user asks the assistant to stop or intends to take over the conversation.",
                "false": "Silence, background sounds, or brief listener acknowledgments such as mm-hmm or uh-huh."
            })),
            score_values: None,
        }
    }

    pub fn conversation() -> [Self; 3] {
        [Self::vad(), Self::turn_completion(), Self::barge_in()]
    }

    pub fn rolling_snr() -> Self {
        Self {
            task: Task::Score,
            question_id: "rolling_snr".into(),
            question: "Score speech SNR over the past 1.28 seconds in ten levels 0 to 9.\nSNR boundaries in dB, from 0 to 9: -10, -5, 0, 5, 10, 15, 20, 25, 30.".into(),
            criteria: Some((0..10).map(|i| Value::String(format!("SNR level {i}."))).collect()),
            score_values: None,
        }
    }

    pub(super) fn prompt(&self, roles: &[&str], stream: bool) -> Result<Prompt> {
        ensure!(
            !self.question.trim().is_empty() && !self.question_id.trim().is_empty(),
            "empty question or question_id"
        );
        ensure!(
            roles.len() == 1 || (!stream && roles.len() == 2),
            "expected one streaming input or one to two offline clips"
        );
        let mut audio = Vec::new();
        for (i, &role) in roles.iter().enumerate() {
            ensure!(
                matches!(role, "input" | "reference" | "comparison"),
                "invalid audio role"
            );
            audio.push(json!({"id": format!("audio_{i}"), "role": role}));
        }
        let criteria = self.criteria.clone().unwrap_or(Value::Null);
        let (criteria, labels) = match self.task {
            Task::Choice => choice(criteria)?,
            Task::Noul => {
                let criteria = if self.criteria.is_none() || criteria == json!([0, 1]) {
                    if stream {
                        json!({"true":"The proposition is supported by the audio.","false":"The proposition is not supported by the audio."})
                    } else {
                        json!({"true":"The proposition in the question is true.","false":"The proposition in the question is false."})
                    }
                } else {
                    ensure!(
                        criteria.as_object().is_some_and(|m| m.len() == 2)
                            && non_empty(&criteria["true"])
                            && non_empty(&criteria["false"]),
                        "Noul expects [0,1] or true/false descriptions"
                    );
                    criteria
                };
                (criteria, vec![])
            }
            Task::Score => {
                let levels: Vec<String> = serde_json::from_value(criteria)?;
                ensure!(
                    (2..=10).contains(&levels.len())
                        && levels.iter().all(|s| !s.trim().is_empty())
                        && levels.iter().collect::<HashSet<_>>().len() == levels.len(),
                    "Score expects 2 to 10 distinct levels"
                );
                let criteria = if stream {
                    Value::Object(
                        levels
                            .iter()
                            .enumerate()
                            .map(|(i, s)| (i.to_string(), json!(s)))
                            .collect(),
                    )
                } else {
                    json!(levels)
                };
                (criteria, levels)
            }
        };
        if let Some(values) = &self.score_values {
            ensure!(
                self.task == Task::Score
                    && values.len() == labels.len()
                    && values.iter().all(|v| v.is_finite())
                    && values.windows(2).all(|p| p[0] < p[1]),
                "score_values must give a strictly increasing finite value per Score level"
            );
        }
        // Key order is part of the model prompt, including the mapping from
        // Choice criteria to the columns of the head. Keep preserve_order on.
        let request = json!({
            "state": {"audio": audio}, "model": "qwen-audio-jev",
            "questions": { (self.question_id.clone()): {
                "type": self.task, "instructions": self.question, "criteria": criteria
            }}
        })
        .to_string();
        ensure!(
            !request.contains("<decide>") && !request.contains("<decide_streaming>"),
            "reserved decision token in request"
        );
        let text = format!(
            "<|im_start|>system\nYou are an audio decision model. Base each answer on the supplied audio.\n\n{request}<|im_end|>\n<|im_start|>user\n<|audio_start|>"
        );
        Ok(Prompt {
            text,
            task: self.task,
            labels,
            id: self.question_id.clone(),
            values: self.score_values.clone(),
        })
    }
}

fn non_empty(v: &Value) -> bool {
    v.as_str().is_some_and(|s| !s.trim().is_empty())
}

fn choice(input: Value) -> Result<(Value, Vec<String>)> {
    let map = match input {
        Value::Object(map) => map,
        Value::Array(items) => {
            let mut map = serde_json::Map::new();
            for item in items {
                let (name, description) = match item {
                    Value::String(name) => (name.clone(), Value::String(name)),
                    Value::Object(mut o) if o.len() == 2 && o.contains_key("description") => (
                        serde_json::from_value(o.remove("name").unwrap_or_default())?,
                        o.remove("description").unwrap(),
                    ),
                    _ => bail!("invalid Choice option"),
                };
                ensure!(
                    map.insert(name, description).is_none(),
                    "duplicate Choice option"
                );
            }
            map
        }
        _ => bail!("missing Choice criteria"),
    };
    ensure!(
        (2..=64).contains(&map.len())
            && map
                .iter()
                .all(|(k, v)| !k.trim().is_empty() && (v.is_null() || non_empty(v))),
        "Choice expects 2 to 64 distinct names and optional descriptions"
    );
    let labels = map.keys().cloned().collect();
    Ok((Value::Object(map), labels))
}

impl Prompt {
    pub fn streaming(questions: &[Question], role: &str) -> Result<Vec<Self>> {
        ensure!(!questions.is_empty(), "expected at least one question");
        let mut ids = HashSet::new();
        let mut has_score = false;
        questions
            .iter()
            .map(|q| {
                ensure!(
                    ids.insert(&q.question_id),
                    "duplicate question_id: {}",
                    q.question_id
                );
                if q.task == Task::Score {
                    ensure!(!has_score, "only one Score question can supply score_level");
                    has_score = true;
                }
                q.prompt(&[role], true)
            })
            .collect()
    }

    pub fn answer(&self, p: Vec<f32>) -> Result<(Answer, Option<usize>)> {
        ensure!(
            p.iter().all(|v| v.is_finite()),
            "non-finite decision probability"
        );
        let best = (0..p.len())
            .reduce(|i, j| if p[i] >= p[j] { i } else { j })
            .unwrap();
        let answer = match self.task {
            Task::Noul => Answer::Noul { noul: p[0] },
            Task::Choice => Answer::Choice {
                choice: self.labels[best].clone(),
                probabilities: self.labels.iter().cloned().zip(p).collect(),
            },
            Task::Score => {
                let score = p
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| i as f64 * v as f64)
                    .sum();
                let mapped_score = self.values.as_ref().map(|values| {
                    values
                        .iter()
                        .zip(&p)
                        .map(|(v, &prob)| v * prob as f64)
                        .sum()
                });
                let score_mapping = self.values.as_ref().map(|values| {
                    json!({
                        "values": values.iter().enumerate().collect::<BTreeMap<_,_>>(),
                        "formula": "mapped_score = sum(probabilities[i] * values[i])"
                    })
                });
                Answer::Score {
                    score,
                    legend: self.labels.iter().cloned().enumerate().collect(),
                    probabilities: p.into_iter().enumerate().collect(),
                    mapped_score,
                    score_mapping,
                }
            }
        };
        Ok((answer, (self.task == Task::Score).then_some(best)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choice_order_matches_projection_columns() {
        let q: Question = serde_json::from_str(
            r#"{"task":"choice","question":"类别？","criteria":{"z":"后","a":null}}"#,
        )
        .unwrap();
        let prompt = q.prompt(&["input"], false).unwrap();
        assert!(prompt.text.contains(r#""criteria":{"z":"后","a":null}"#));
        let (r, _) = prompt.answer(vec![0.8, 0.2]).unwrap();
        let Answer::Choice {
            choice,
            probabilities,
        } = &r
        else {
            panic!()
        };
        assert_eq!(choice, "z");
        assert_eq!(probabilities["a"], 0.2);
    }

    #[test]
    fn streaming_prompts_and_expected_score() {
        let mut q = Question::rolling_snr();
        q.criteria = Some(json!(["low", "middle", "high"]));
        q.score_values = Some(vec![1., 2., 5.]);
        let p = q.prompt(&["input"], true).unwrap();
        assert!(
            p.text
                .contains(r#""criteria":{"0":"low","1":"middle","2":"high"}"#)
        );
        let (r, level) = p.answer(vec![0.25, 0.25, 0.5]).unwrap();
        let Answer::Score {
            score,
            mapped_score,
            ..
        } = &r
        else {
            panic!()
        };
        assert_eq!(level, Some(2));
        assert_eq!(*score, 1.25);
        assert_eq!(*mapped_score, Some(3.25));
        assert!(q.prompt(&["input", "input"], true).is_err());
        q.score_values = Some(vec![1., 2., 2.]);
        assert!(q.prompt(&["input"], true).is_err());
    }

    #[test]
    fn validate_stream_questions_before_prefill() {
        let prompts = Prompt::streaming(&Question::conversation(), "input").unwrap();
        assert_eq!(
            prompts.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
            ["vad", "turn_completion", "barge_in"]
        );
        assert!(Prompt::streaming(&[], "input").is_err());
        assert!(Prompt::streaming(&[Question::vad(), Question::vad()], "input").is_err());
        let mut score = Question::rolling_snr();
        score.question_id = "other".into();
        assert!(Prompt::streaming(&[Question::rolling_snr(), score], "input").is_err());
        assert!(Prompt::streaming(&[Question::vad(), Question::rolling_snr()], "input").is_ok());
    }

    #[test]
    fn reject_reserved_tokens_and_bad_options() {
        let mut q = Question::vad();
        q.question.push_str("<decide_streaming>");
        assert!(q.prompt(&["input"], true).is_err());
        assert!(choice(json!(["yes", "yes"])).is_err());
        assert!(choice(json!({"yes":"ok"})).is_err());
    }
}
