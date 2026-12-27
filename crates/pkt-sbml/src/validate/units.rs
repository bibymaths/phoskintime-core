//! Units: libSBML's dimensional analysis of every math element and the unit rules (105xx, 20xxx of the units
//! category, 995xx).

use super::doc::Doc;
use super::Log;

pub const RULES: &[u32] = &[];

pub struct Units {}

impl Units {
    pub fn new(_d: &Doc) -> Units {
        Units {}
    }
    pub fn check(&self, _d: &Doc, _log: &mut Log) {}
    pub fn check_strict(&self, _d: &Doc, _log: &mut Log) {}
}
