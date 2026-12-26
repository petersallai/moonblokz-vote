//! This crate's log records (FR64): the vote steps of a block. The one place
//! outside the tests that knows the `logging` feature (DEC-634); records go
//! through the `log` crate (DEC-625).

use core::fmt;

use moonblokz_chain_types::BlockView;

/// The steps of a block that touched one node, joined with `+`.
pub(crate) struct Steps(pub(crate) [Option<&'static str>; 7]);

impl fmt::Display for Steps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut between = "";
        for step in self.0.iter().flatten() {
            write!(f, "{between}{step}")?;
            between = "+";
        }
        Ok(())
    }
}

/// The records of one block, made in the pass that writes the votes. Without
/// the feature it has no size and does nothing.
pub(crate) struct Tally {
    #[cfg(feature = "logging")]
    sums: Option<Sums>,
}

#[cfg(feature = "logging")]
#[derive(Default)]
struct Sums {
    nodes: u32,
    before: u64,
    after: u64,
}

#[cfg(feature = "logging")]
impl Tally {
    pub(crate) fn start() -> Self {
        Self {
            sums: log::log_enabled!(log::Level::Trace).then(Sums::default),
        }
    }

    /// `node`'s vote goes from `before` to `after`; `steps` tells what did it,
    /// `None` for interest alone (DEC-654).
    #[inline(always)]
    pub(crate) fn node(
        &mut self,
        node: usize,
        before: u32,
        after: u32,
        steps: impl FnOnce() -> Option<Steps>,
    ) {
        let Some(sums) = &mut self.sums else {
            return;
        };
        sums.nodes += u32::from(after > 0);
        sums.before += u64::from(before);
        sums.after += u64::from(after);
        if let Some(steps) = steps() {
            log::trace!("vote node={node} step={steps} before={before} after={after}");
        }
    }

    /// The closing line: two nodes whose votes drift apart differ in it from
    /// the first such block on.
    pub(crate) fn end(self, direction: &'static str, block: &BlockView<'_>) {
        struct Hex([u8; 32]);
        impl fmt::Display for Hex {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                self.0.iter().try_for_each(|byte| write!(f, "{byte:02x}"))
            }
        }
        if let Some(sums) = self.sums {
            log::trace!(
                "votes dir={direction} block={}:{} nodes={} before={} after={}",
                block.sequence(),
                Hex(block.hash()),
                sums.nodes,
                sums.before,
                sums.after
            );
        }
    }
}

#[cfg(not(feature = "logging"))]
impl Tally {
    #[inline(always)]
    pub(crate) fn start() -> Self {
        Self {}
    }

    #[inline(always)]
    pub(crate) fn node(
        &mut self,
        _node: usize,
        _before: u32,
        _after: u32,
        _steps: impl FnOnce() -> Option<Steps>,
    ) {
    }

    #[inline(always)]
    pub(crate) fn end(self, _direction: &'static str, _block: &BlockView<'_>) {}
}
