//! comp flattening.

use super::doc::Sbml;
use super::{refuse, Properties, Refusal, Refused};

pub fn flatten(_s: &mut Sbml, _text: &str, _p: &Properties) -> Result<bool, Refused> {
    Err(refuse(Refusal::Unsupported, "flatten comp is not implemented yet"))
}
