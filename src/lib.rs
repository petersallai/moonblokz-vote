#![no_std]

//! # moonblokz-vote
//!
//! Standalone MoonBlokz vote engine — a per-node accumulated-vote registry
//! that applies FR37 forward accumulation. Story 3.3 adds FR38 next-eligible-
//! creator selection.
//!
//! **Leaf-crate discipline.** The only direct dependency is
//! `moonblokz-chain-types` (for `BlockView<'_>` / `TransactionView<'_>` /
//! `ComplexTransactionView<'_>`). **No** direct dependency on
//! `moonblokz-blockchain`, crypto, or radio. `moonblokz-chain-types`
//! mandates one Schnorr backend feature, so `moonblokz-crypto` is present
//! in the transitive tree.
//!
//! The crate is fully deterministic and holds no PRNG: FR38 creator
//! ordering is deterministic (descending vote, ascending node-id
//! tie-break), and no planned story consumes vote-side randomness.
//!
//! Vote-target scoring is upstream / out of scope per ADR-007. The vote
//! engine consumes the `vote: u32` field already present on each transaction
//! (populated by the transaction author).
//!
//! ## FR37 forward accumulation (Story 3.1)
//!
//! [`VoteEngine::apply_block`] applies the FR37 steps in this order:
//!
//! 1. **Anti-capture interest** — every node's `accumulated_vote` gets
//!    `av += min(floor(av × vote_interest / vote_scale), vote_scale)`
//!    using checked `u32` arithmetic, including the creator before the later
//!    reset. `vote_scale` is also the per-block interest bump cap.
//! 2. **Vote credits** — every node named by at least one payload
//!    transaction's `vote` gains exactly one `vote_scale` credit, however many
//!    name it (the per-target credit cap, DEC-176; Story 7.2), using checked
//!    `u32` arithmetic. Zero-input UTXO carry-forward complex transactions
//!    count for nothing (FR51 replay-safety).
//! 3. **Resets** — the block creator's `accumulated_vote` is zeroed, so a
//!    creator voting for themselves in their own block does not retain those
//!    votes; with it, a deviation block's first-voted node (the deviation
//!    penalty below) and a fact block's equivocator (the twin reset below).
//! 4. **Liveness credit** (DEC-178, Story 7.2) — after the resets, the creator
//!    of block `s − H`, which the caller passes when the credit is due, gains
//!    `⌈vote_scale / vote_interest⌉`, the smallest vote that earns interest —
//!    unless `vote_interest = 0`, the caller's `credit_excluded` names it, or it
//!    is under a late-node hold. A node step 3 reset keeps its 0 (DEC-342 for
//!    the deviation's first-voted node): the reset wins over the credit.
//!
//! Every node's result depends only on its own pre-block value and the block,
//! so apply and undo compute it per node, first as a preflight and then as
//! the commit: a failing step mutates nothing.
//!
//! Deviation-block penalty: a deviation block is one whose `first_voted_node`
//! differs from its creator (FR45); the `first_voted_node`'s accumulated vote is
//! also reset (grace-period penalty per FR47, once per fallback cycle).
//!
//! ## Equivocation penalty (FR72, Story 6.13, DEC-279)
//!
//! A twin fact block (`payload_type = 5`) resets its equivocator `c` (the proof
//! header's creator) after step 3, the "twin reset"; its payload carries `c`'s
//! pre-reset value as the snapshot [`VoteEngine::undo_block`] restores from. In
//! the `H` blocks after a fact block no step-2 credit reaches `c`: the caller
//! names those nodes with the `credit_excluded` predicate, derived from the
//! window, so the engine keeps no exclusion state.
//!
//! ## Late-node penalty (FR37, Story 7.7; DEC-184, DEC-337, DEC-338, DEC-344, DEC-346)
//!
//! An approval evidence block (`payload_type = 4`) lists the nodes ranked above
//! its proposer at the deviation's parent, the originally-top node first, each
//! with its vote after the evidence block's interest step. The block resets
//! every listed node to 0 with the step-3 resets, and [`VoteEngine::undo_block`]
//! restores each from its listed value. For the `L = min(H, 255)` blocks after
//! it each listed node is **held**: no step-2 credit and no liveness credit.
//! Only evidence blocks open a hold. The engine keeps one count per node,
//! `late_held` — the evidence blocks among the last `L` that list it — and
//! updates it inside the same per-node step: the caller passes block `s − L`
//! as `exit` when it is an evidence block, so after block `s` a count is
//! `count + listed(s) − listed(s − L)`, the holds in force at `s + 1`. The
//! block's own credits read the count before that update. `L` is the caller's:
//! the engine never sees `H`.
//!
//! ## Header snapshots (FR37, Story 6.2 D5 / DEC-156)
//!
//! A block's `consumed_votes` is its creator's accumulated vote after step 1
//! and **before** step 2, and a deviation block's
//! `consumed_votes_from_first_voted_node` is the first-voted node's value at the
//! same point. A block's own credits therefore never enter its value, while
//! step 3 still wipes the credits a block gives its own creator. Because the
//! first-voted node leads the creator order (FR38) and interest is monotone, a
//! deviation block is never valued above the normal block it replaces.
//! [`VoteEngine::check_header`] verifies the snapshots (I-09, FR9 Tier 3), and
//! [`VoteEngine::undo_block`] restores both nodes from them.

mod logging;

use core::cmp::Ordering;
use core::num::NonZeroU16;
use logging::{Steps, Tally};
use moonblokz_chain_types::{
    ApprovalView, BlockView, PAYLOAD_TYPE_APPROVAL, PAYLOAD_TYPE_TWIN_FACT, TwinFactView,
};

/// A twin fact block's equivocator and its pre-reset snapshot (FR72), or `None`
/// for any other block (or a type-5 payload that does not frame, which Tier 1
/// refuses before any apply).
fn twin_reset(block: &BlockView<'_>) -> Option<(u32, u32)> {
    if block.payload_type() != PAYLOAD_TYPE_TWIN_FACT {
        return None;
    }
    TwinFactView::from_payload(block.payload()).map(|proof| (proof.creator(), proof.snapshot()))
}

/// The vote an approval evidence block lists for `node_id` — its value after
/// the block's interest step, the snapshot its reset is undone from (DEC-184,
/// DEC-344) — or `None` when the block does not list it, as for every other
/// block (and a type-4 payload that does not frame, which Tier 1 refuses before
/// any apply). The first entry naming the node wins; a judged list names each
/// node once. An id at or beyond `MAX_NODES` matches no node.
fn listed(block: &BlockView<'_>, node_id: usize) -> Option<u32> {
    if block.payload_type() != PAYLOAD_TYPE_APPROVAL {
        return None;
    }
    let list = ApprovalView::from_payload(block.payload())?;
    (0..usize::from(list.late_count())).find_map(|i| {
        list.late_entry(i)
            .filter(|&(id, _)| id as usize == node_id)
            .map(|(_, vote)| vote)
    })
}

/// The nodes [`VoteEngine::undo_block`] restores from a snapshot rather than
/// by subtraction: the creator (`consumed_votes`), a deviation's first-voted
/// node and a fact block's equivocator, with their values.
struct Snapshots {
    creator_idx: usize,
    victim: Option<(usize, u32)>,
    twin: Option<(usize, u32)>,
}

/// Errors returned when a vote-state transition would violate the reversible
/// `u32` accumulated-vote contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoteEngineError {
    /// Applying interest or a vote credit would exceed `u32::MAX`.
    AccumulatedVoteOverflow,
    /// Reversing a vote credit would subtract below zero.
    AccumulatedVoteUnderflow,
    /// The post-interest value is not reachable from the configured growth function.
    UnreachableInterestState,
    /// A late-node hold count would leave `0..=255` (DEC-338): an exit releasing
    /// a hold that was never opened, or more than 255 holds at once. Neither
    /// happens on any chain (a count is at most `L ≤ 255`); it is the caller's
    /// state, never evidence.
    HoldCountOutOfRange,
    /// The engine holds no FR37 parameters yet, so no vote effect can be
    /// computed. A node has none until a chain configuration is loaded
    /// (`moonblokz-blockchain` parameterizes the engine from the FR56
    /// configuration handle); reading this error means a caller reached a vote
    /// effect before that happened.
    NotParameterized,
}

/// The FR37 parameters, held together because they are set together and are
/// meaningless apart: `cap_threshold` is derived from the other two.
///
/// Bundled into one `Option` rather than three fields so that "parameterized"
/// is a single state rather than an invariant spread over three values. The
/// `NonZeroU16` gives `Option<VoteParams>` a niche, so the wrapper is free.
#[derive(Clone, Copy)]
#[cfg_attr(any(test, feature = "test-oracle"), derive(PartialEq, Eq))]
struct VoteParams {
    vote_scale: NonZeroU16,
    vote_interest: u8,
    // Smallest `av` for which `floor(av * vote_interest / vote_scale) >= vote_scale`.
    // Above this point the interest bump is capped at `vote_scale`, so growth is linear.
    cap_threshold: u32,
}

/// Per-node accumulated-vote registry (FR37 forward accumulation).
///
/// The engine is constructed **unparameterized**: the accumulated-vote array is
/// meaningful on its own (all zero), while the FR37 parameters are chain
/// configuration the node may not hold yet. Every vote effect therefore
/// answers [`VoteEngineError::NotParameterized`] until [`Self::reset`] supplies
/// them; the queries need no parameters and stay infallible.
///
/// Const generic:
/// - `MAX_NODES`: workspace node-roster capacity (architecture §5 default: 1000).
#[cfg_attr(any(test, feature = "test-oracle"), derive(PartialEq, Eq))]
pub struct VoteEngine<const MAX_NODES: usize> {
    accumulated_vote: [u32; MAX_NODES],
    /// The late-node hold count (DEC-338): per node, the approval evidence
    /// blocks among the last `L` applied that list it. `> 0` means held.
    late_held: [u8; MAX_NODES],
    params: Option<VoteParams>,
}

impl<const MAX_NODES: usize> VoteEngine<MAX_NODES> {
    /// Constructs the engine in place, inside caller-provided storage, and
    /// hands back a `&mut` to the initialized value. This is the type's
    /// **only** constructor: there is no by-value `new()`, because `Self`
    /// carries a `MAX_NODES * 4`-byte array (~3.9 KB at the architecture §5
    /// default `MAX_NODES = 1000`) and no construction technique *inside* a
    /// function that returns `Self` by value can avoid a
    /// `size_of::<Self>()`-sized transient stack allocation somewhere.
    /// Writing straight into `slot` sidesteps that floor entirely — see
    /// `moonblokz_blockchain::api::Blockchain::init`'s doc comment for the
    /// full mechanism and the required embedded usage pattern (a task-local
    /// `MaybeUninit` kept alive across an `.await`).
    ///
    /// - `vote_scale` / `vote_interest` — chain-config parameters read from
    ///   the caller's `ChainConfigTrait` at engine-construction time.
    ///   `vote_scale` is non-zero because FR37 uses it as both the denominator
    ///   of the anti-capture interest rule and the maximum per-block interest
    ///   bump. Each transaction vote credit is also worth one `vote_scale`.
    ///
    /// The engine is fully deterministic and takes no PRNG seed — FR38
    /// creator ordering needs no randomness (architecture §2.3, 2026-07-04
    /// revision). If chain-config becomes dynamic in a later story, the
    /// engine can be re-parameterized through [`Self::reset`].
    ///
    /// This function is **safe**: a `&mut MaybeUninit<Self>` already
    /// guarantees a non-null, aligned, exclusively borrowed destination that
    /// is valid for writes, and the caller only receives the `&mut Self` once
    /// every field has been written — a panic before that point leaves `slot`
    /// uninitialized, which is a safe state (nothing is dropped). If `slot`
    /// already held an initialized value it is leaked rather than dropped;
    /// every field here is plain data, so that is a no-op.
    pub fn init(slot: &mut core::mem::MaybeUninit<Self>) -> &mut Self {
        let p = slot.as_mut_ptr();
        // SAFETY: `p` is derived from a live `&mut MaybeUninit<Self>`, so it is
        // non-null, aligned, valid for writes of `Self` and not aliased for the
        // duration of this call. Every field is written below and none is read
        // before its write.
        unsafe {
            // All-zero `u32` array: `write_bytes` (memset) is correct (no
            // representation ambiguity for a primitive integer) and never
            // materializes a `MAX_NODES * 4`-byte value anywhere, unlike a
            // bulk `.write([0u32; MAX_NODES])` would. `count` here is a
            // count of `u32` elements, not bytes.
            let accumulated_vote_ptr = (&raw mut (*p).accumulated_vote).cast::<u32>();
            accumulated_vote_ptr.write_bytes(0u8, MAX_NODES);

            // The hold counts, likewise zeroed in place (`MAX_NODES` `u8`s).
            let late_held_ptr = (&raw mut (*p).late_held).cast::<u8>();
            late_held_ptr.write_bytes(0u8, MAX_NODES);

            // A real `None`, written as a value: `Option<VoteParams>` is
            // niche-encoded, but that layout is not something `unsafe` code may
            // assume, so the discriminant is never memset into place.
            (&raw mut (*p).params).write(None);
        }
        // SAFETY: every field of `Self` was written above.
        unsafe { slot.assume_init_mut() }
    }

    /// Parameterizes and empties a live engine in place (FR3 "not resumable
    /// — clean working set on re-entry"), and is the **only** way an engine
    /// becomes usable: until it runs, every vote effect answers
    /// [`VoteEngineError::NotParameterized`].
    ///
    /// No `MAX_NODES`-scaled temporary is materialized: the array is zeroed
    /// where it already lives.
    pub fn reset(&mut self, vote_scale: NonZeroU16, vote_interest: u8) {
        self.clear();
        self.params = Some(VoteParams {
            vote_scale,
            vote_interest,
            cap_threshold: Self::compute_cap_threshold(vote_scale, vote_interest),
        });
    }

    /// Empties the accumulated-vote state and the late-node hold counts,
    /// leaving the FR37 parameters as they are (or absent, if they never
    /// arrived).
    ///
    /// This is the FR3/FR5 "clean working set" step for the case where the
    /// caller has no configuration to parameterize with — it must still be able
    /// to guarantee that no partial projection survives.
    pub fn clear(&mut self) {
        // `fill` lowers to a memset over the array in place; it never
        // materializes a `MAX_NODES`-scaled value the way an assignment from a
        // literal would.
        self.accumulated_vote.fill(0);
        self.late_held.fill(0);
    }

    /// The FR37 parameters, or the refusal every vote effect returns without
    /// them.
    fn params(&self) -> Result<VoteParams, VoteEngineError> {
        self.params.ok_or(VoteEngineError::NotParameterized)
    }

    /// The by-value constructor, kept as the **executable specification** of
    /// [`Self::init`]: a plain struct literal, which the language forces to
    /// name every field, so adding a field to `VoteEngine` is a compile error
    /// here until the literal — and therefore the specification — is updated.
    /// The equivalence test then holds `init` to it field by field.
    ///
    /// Test-only (`cfg(test)` or the `test-oracle` feature): returning `Self`
    /// by value costs a `size_of::<Self>()`-sized transient, which is exactly
    /// what `init` exists to avoid on the embedded stack. Never a production
    /// code path.
    // `Default` is deliberately not implemented: it would put a by-value
    // constructor on the production surface, which is exactly what `init`
    // exists to keep off it.
    #[allow(clippy::new_without_default)]
    #[cfg(any(test, feature = "test-oracle"))]
    pub fn new() -> Self {
        Self {
            accumulated_vote: [0u32; MAX_NODES],
            late_held: [0u8; MAX_NODES],
            params: None,
        }
    }

    /// Test-only stand-in that goes through the production path: runs
    /// [`Self::init`] into a local slot, parameterizes it, and moves the
    /// finished value out.
    #[cfg(test)]
    fn new_for_test(vote_scale: NonZeroU16, vote_interest: u8) -> Self {
        let mut slot = core::mem::MaybeUninit::<Self>::uninit();
        let engine = Self::init(&mut slot);
        engine.reset(vote_scale, vote_interest);
        // SAFETY: `init` returned, so every field of `slot` is initialized.
        unsafe { slot.assume_init() }
    }

    fn compute_cap_threshold(vote_scale: NonZeroU16, vote_interest: u8) -> u32 {
        if vote_interest == 0 {
            return u32::MAX;
        }
        let scale = vote_scale.get() as u32;
        let interest = vote_interest as u32;
        // `u16::MAX * u16::MAX + u8::MAX` still fits in `u32`.
        (scale * scale).div_ceil(interest)
    }

    fn interest_bump_for(p: VoteParams, av: u32) -> u32 {
        if av == 0 || p.vote_interest == 0 {
            return 0;
        }
        let scale = p.vote_scale.get() as u32;
        if av >= p.cap_threshold {
            return scale;
        }
        // Safe below `cap_threshold`: `av * vote_interest < vote_scale^2`,
        // and `u16::MAX^2` fits in `u32`.
        (av * p.vote_interest as u32) / scale
    }

    /// The FR37 step-1 interest applied to `value` under this engine's
    /// parameters: the post-interest snapshot `I(av)` (DEC-156) a vote takes
    /// in the next block. Fails like [`Self::apply_block`]: on overflow, and
    /// with no parameters.
    pub fn grown(&self, value: u32) -> Result<u32, VoteEngineError> {
        Self::apply_growth_to_value(self.params()?, value)
    }

    fn apply_growth_to_value(p: VoteParams, av: u32) -> Result<u32, VoteEngineError> {
        av.checked_add(Self::interest_bump_for(p, av))
            .ok_or(VoteEngineError::AccumulatedVoteOverflow)
    }

    fn undo_growth_value(p: VoteParams, after: u32) -> Result<u32, VoteEngineError> {
        let scale = p.vote_scale.get() as u32;

        // Fast path for the capped linear region: `after = before + vote_scale`.
        if let Some(min_capped_after) = p.cap_threshold.checked_add(scale)
            && after >= min_capped_after
        {
            let before = after - scale;
            if before >= p.cap_threshold && Self::apply_growth_to_value(p, before) == Ok(after) {
                return Ok(before);
            }
        }

        // General exact inverse. `f(x) = x + bump(x)` is strictly increasing,
        // so a reachable `after` has exactly one pre-image. Any pre-image
        // satisfies `x = after - bump(x)`; with `bump` non-decreasing and
        // `x <= after`, `bump(x)` is pinned between `bump(lo)` and
        // `bump(after)`, bounding the pre-image to
        // `after - bump(after) <= x <= after - bump(lo)`. This shrinks the
        // search from `0..=after` to on the order of `vote_interest`
        // candidates. Saturating: degenerate configs
        // (`vote_interest > vote_scale`) can make `bump(after)` exceed a
        // small `after`.
        let mut lo = after.saturating_sub(Self::interest_bump_for(p, after));
        let mut hi = after.saturating_sub(Self::interest_bump_for(p, lo));
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            match Self::apply_growth_to_value(p, mid) {
                Ok(grown) => match grown.cmp(&after) {
                    Ordering::Equal => return Ok(mid),
                    Ordering::Less => {
                        if mid == u32::MAX {
                            break;
                        }
                        lo = mid + 1;
                    }
                    Ordering::Greater => {
                        if mid == 0 {
                            break;
                        }
                        hi = mid - 1;
                    }
                },
                Err(VoteEngineError::AccumulatedVoteOverflow) => {
                    if mid == 0 {
                        break;
                    }
                    hi = mid - 1;
                }
                Err(err) => return Err(err),
            }
        }

        Err(VoteEngineError::UnreachableInterestState)
    }

    /// Applies the FR37 forward accumulation for `block` (steps 1–4).
    ///
    /// See module-level docs for the step ordering and rationale. Returns an
    /// error instead of saturating if an accepted block would overflow the
    /// reversible `u32` accumulated-vote state. `credit_excluded(node)` names
    /// the nodes whose credits this block drops (FR72): a transaction voting
    /// for one stays valid, only its credit is lost; a node under a late-node
    /// hold is dropped the same way by the engine itself. `liveness` is the
    /// creator of block `s − H` when the step-4 liveness credit is due
    /// (DEC-178: `s ≥ H`, and in a window-anchored FR3 pass `s ≥ a + H`); the
    /// engine applies its own exclusions. `exit` is block `s − L` when it is an
    /// approval evidence block whose hold ends with this block (DEC-346), else
    /// `None`.
    ///
    /// Atomic on failure: every node's post-apply value is preflighted before
    /// any slot is written, so an error leaves the state unchanged.
    pub fn apply_block(
        &mut self,
        block: BlockView<'_>,
        credit_excluded: impl Fn(u32) -> bool,
        liveness: Option<u32>,
        exit: Option<BlockView<'_>>,
    ) -> Result<(), VoteEngineError> {
        let params = self.params()?;
        let candidate = Self::liveness_candidate(params, liveness);
        let exit = exit.as_ref();
        // Preflight: compute every node's post-apply value without mutating, so
        // arithmetic errors fail closed and leave the state unchanged.
        for node_id in 0..MAX_NODES {
            self.apply_value_for(params, node_id, &block, exit, candidate, &credit_excluded)?;
        }
        // Commit: the identical per-node computation, now writing. Each node's
        // value depends only on its own pre-apply slots plus the blocks.
        let mut tally = Tally::start();
        for node_id in 0..MAX_NODES {
            let (value, held) =
                self.apply_value_for(params, node_id, &block, exit, candidate, &credit_excluded)?;
            let before = self.accumulated_vote[node_id];
            tally.node(node_id, before, value, || {
                Self::steps_of(
                    params, node_id, &block, exit, candidate, before, value, held,
                )
            });
            self.accumulated_vote[node_id] = value;
            self.late_held[node_id] = held;
        }
        tally.end("apply", &block);
        Ok(())
    }

    /// For the log record: the steps by which `block` takes `node_id`'s vote
    /// from `below` to `above`, or `None` when interest alone does. `held` is
    /// the hold count above the block. Whether a credit was given is read off
    /// the values, so the caller's predicate, which may read the storage, is
    /// not asked again.
    #[allow(clippy::too_many_arguments)]
    fn steps_of(
        params: VoteParams,
        node_id: usize,
        block: &BlockView<'_>,
        exit: Option<&BlockView<'_>>,
        candidate: Option<usize>,
        below: u32,
        above: u32,
        held: u8,
    ) -> Option<Steps> {
        let creator = block.creator() as usize;
        let first_voted = block.first_voted_node() as usize;
        let hold_ends = held == 0 && Self::hold_moves(block, exit, node_id).1 > 0;
        let moved = Self::apply_growth_to_value(params, below) != Ok(above);
        if !moved && !hold_ends {
            return None;
        }
        let reset = Self::reset_by(block, node_id);
        let step = |holds: bool, word| (moved && holds).then_some(word);
        Some(Steps([
            step(node_id == creator, "creator"),
            step(first_voted != creator && node_id == first_voted, "penalty"),
            step(
                twin_reset(block).is_some_and(|(node, _)| node as usize == node_id),
                "twin",
            ),
            step(listed(block, node_id).is_some(), "late"),
            step(!reset && Self::credited(block, node_id), "credit"),
            step(!reset && candidate == Some(node_id), "liveness"),
            hold_ends.then_some("hold-end"),
        ]))
    }

    /// One node's post-apply accumulated vote and hold count, without mutating
    /// anything, in FR37 order:
    ///
    /// 1. anti-capture interest (every node, the creator included);
    /// 2. one `vote_scale` credit if at least one counted transaction names the
    ///    node, however many do (the per-target cap, DEC-176), none to a
    ///    credit-excluded or held node;
    /// 3. the creator reset; then the deviation penalty (FR47: a first-voted
    ///    node other than the creator, its snapshot verified by `check_header`),
    ///    the twin reset (FR72) and the late-node reset (an evidence block's
    ///    listed nodes, DEC-344), which wipe whatever credits the block gave;
    /// 4. the liveness credit `⌈vote_scale / vote_interest⌉` to the candidate
    ///    (DEC-178) unless it is credit-excluded or held; never a node the
    ///    block resets.
    ///
    /// The credits read the hold count before this block; the count then
    /// becomes [`Self::held_after`]'s.
    fn apply_value_for(
        &self,
        params: VoteParams,
        node_id: usize,
        block: &BlockView<'_>,
        exit: Option<&BlockView<'_>>,
        candidate: Option<usize>,
        credit_excluded: &impl Fn(u32) -> bool,
    ) -> Result<(u32, u8), VoteEngineError> {
        let held = self.late_held[node_id] > 0;
        let count = Self::held_after(self.late_held[node_id], block, exit, node_id)?;
        let mut value = Self::apply_growth_to_value(params, self.accumulated_vote[node_id])?;
        if Self::credited(block, node_id) && !held && !credit_excluded(node_id as u32) {
            value = value
                .checked_add(params.vote_scale.get() as u32)
                .ok_or(VoteEngineError::AccumulatedVoteOverflow)?;
        }
        if Self::reset_by(block, node_id) {
            return Ok((0, count));
        }
        if candidate == Some(node_id) && !held && !credit_excluded(node_id as u32) {
            value = value
                .checked_add(Self::liveness_credit(params))
                .ok_or(VoteEngineError::AccumulatedVoteOverflow)?;
        }
        Ok((value, count))
    }

    /// A node's hold count after `block` from `count` before it (DEC-338,
    /// DEC-346): one more if `block` lists it, one less if `exit` — the
    /// evidence block whose hold ends with this block — does.
    fn held_after(
        count: u8,
        block: &BlockView<'_>,
        exit: Option<&BlockView<'_>>,
        node_id: usize,
    ) -> Result<u8, VoteEngineError> {
        let (entering, leaving) = Self::hold_moves(block, exit, node_id);
        (u16::from(count) + entering)
            .checked_sub(leaving)
            .and_then(|held| u8::try_from(held).ok())
            .ok_or(VoteEngineError::HoldCountOutOfRange)
    }

    /// The exact inverse of [`Self::held_after`]: the count before `block`.
    fn held_before(
        count: u8,
        block: &BlockView<'_>,
        exit: Option<&BlockView<'_>>,
        node_id: usize,
    ) -> Result<u8, VoteEngineError> {
        let (entering, leaving) = Self::hold_moves(block, exit, node_id);
        (u16::from(count) + leaving)
            .checked_sub(entering)
            .and_then(|held| u8::try_from(held).ok())
            .ok_or(VoteEngineError::HoldCountOutOfRange)
    }

    /// Whether `block` opens a hold on `node_id` and whether `exit` ends one:
    /// both by the one definition of a held node, a listed one (DEC-344).
    fn hold_moves(
        block: &BlockView<'_>,
        exit: Option<&BlockView<'_>>,
        node_id: usize,
    ) -> (u16, u16) {
        let entering = u16::from(listed(block, node_id).is_some());
        let leaving = u16::from(exit.is_some_and(|exit| listed(exit, node_id).is_some()));
        (entering, leaving)
    }

    /// Whether at least one of `block`'s counted transactions votes for
    /// `node_id`. FR51 replay-safety: a zero-input UTXO carry-forward counts
    /// for nothing. A target at or beyond `MAX_NODES` never matches a node.
    fn credited(block: &BlockView<'_>, node_id: usize) -> bool {
        block.transactions().is_some_and(|payload| {
            payload.iter().any(|tx| {
                tx.as_complex()
                    .is_none_or(|complex| complex.input_count() != 0)
                    && tx.vote() as usize == node_id
            })
        })
    }

    /// Whether `block` resets `node_id`: its creator (step 3), a deviation's
    /// first-voted node (FR47), a fact block's equivocator (FR72) or a node an
    /// approval evidence block lists (DEC-184, DEC-344).
    fn reset_by(block: &BlockView<'_>, node_id: usize) -> bool {
        let creator = block.creator() as usize;
        let first_voted = block.first_voted_node() as usize;
        node_id == creator
            || (first_voted != creator && node_id == first_voted)
            || twin_reset(block).is_some_and(|(equivocator, _)| equivocator as usize == node_id)
            || listed(block, node_id).is_some()
    }

    /// The step-4 liveness credit `F = ⌈vote_scale / vote_interest⌉` (DEC-178);
    /// only called with `vote_interest > 0`.
    fn liveness_credit(params: VoteParams) -> u32 {
        (params.vote_scale.get() as u32).div_ceil(params.vote_interest as u32)
    }

    /// The node the step-4 liveness credit may go to (DEC-178): the caller's
    /// `liveness` candidate (the creator of block `s − H`), unless
    /// `vote_interest = 0`. The per-node step then skips it when it is
    /// credit-excluded (the FR72 credit drop) or held (the late-node hold),
    /// as for its step-2 credit; apply and undo decide it identically.
    ///
    /// A node `block` resets — its creator, the equivocator a fact block
    /// names, the originally-top node a deviation block penalizes (DEC-342)
    /// or a node an evidence block lists — gets no credit by construction:
    /// [`Self::apply_value_for`] returns its reset 0 before the credit, and
    /// [`Self::undo_value_for`] restores it from its snapshot.
    fn liveness_candidate(params: VoteParams, liveness: Option<u32>) -> Option<usize> {
        let idx = liveness? as usize;
        (params.vote_interest > 0 && idx < MAX_NODES).then_some(idx)
    }

    /// Applies the exact inverse of [`apply_block`](Self::apply_block), with
    /// the same `credit_excluded`, `liveness` and `exit`.
    ///
    /// Reverses the FR37 forward steps in reverse order (resets → vote credits
    /// → anti-capture interest) using the pre-reset snapshots the block
    /// carries:
    ///
    /// - `block.consumed_votes()` — the creator's post-interest, pre-credit value
    ///   (FR37, DEC-156).
    /// - `block.consumed_votes_from_first_voted_node()` — for a deviation block
    ///   (`first_voted_node != creator`), the penalized node's post-interest,
    ///   pre-credit value.
    /// - a twin fact block's equivocator snapshot (FR72) and an evidence
    ///   block's listed values (DEC-184, DEC-344), the same point.
    ///
    /// Every snapshot precedes the block's credits, and the reset wiped those
    /// credits, so no reset node gets a credit subtraction: each is restored as
    /// the interest pre-image of its snapshot. The snapshots must be true
    /// ([`Self::check_header`], the Tier-3 evidence check); the blockchain
    /// verifies them before applying. The hold counts return to their values
    /// before the block first, and the credits are undone against them.
    ///
    /// Interest rollback uses an exact monotonic inverse search for the configured
    /// capped growth function. If a post-interest value is not reachable, the method
    /// returns [`VoteEngineError::UnreachableInterestState`] rather than guessing.
    ///
    /// Atomic on failure: every node's post-undo value is preflighted before
    /// any slot is written (the same fail-closed discipline as
    /// [`apply_block`](Self::apply_block)), so an error leaves the
    /// accumulated-vote state unchanged.
    pub fn undo_block(
        &mut self,
        block: BlockView<'_>,
        credit_excluded: impl Fn(u32) -> bool,
        liveness: Option<u32>,
        exit: Option<BlockView<'_>>,
    ) -> Result<(), VoteEngineError> {
        let params = self.params()?;
        let candidate = Self::liveness_candidate(params, liveness);
        let exit = exit.as_ref();
        let creator_idx = block.creator() as usize;
        // Only a deviation block (`first_voted_node != creator`, FR45) penalized
        // a second node and recorded its snapshot.
        let first_voted = block.first_voted_node() as usize;
        let victim = (first_voted != creator_idx && first_voted < MAX_NODES)
            .then_some((first_voted, block.consumed_votes_from_first_voted_node()));
        // A twin fact block reset its equivocator and recorded its snapshot.
        let twin = twin_reset(&block)
            .map(|(node, snapshot)| (node as usize, snapshot))
            .filter(|(node, _)| *node < MAX_NODES);
        let snapshots = Snapshots {
            creator_idx,
            victim,
            twin,
        };

        // Preflight: compute every node's post-undo value without mutating, so
        // arithmetic errors fail closed and leave the state unchanged.
        for node_id in 0..MAX_NODES {
            self.undo_value_for(
                params,
                node_id,
                &block,
                exit,
                &snapshots,
                candidate,
                &credit_excluded,
            )?;
        }

        // Commit: repeat the identical per-node computation, now writing. Each
        // node's value depends only on its own pre-undo slots plus the blocks,
        // so in-place writes cannot influence later nodes.
        let mut tally = Tally::start();
        for node_id in 0..MAX_NODES {
            let (value, held) = self.undo_value_for(
                params,
                node_id,
                &block,
                exit,
                &snapshots,
                candidate,
                &credit_excluded,
            )?;
            let (above, held_above) = (self.accumulated_vote[node_id], self.late_held[node_id]);
            tally.node(node_id, above, value, || {
                Self::steps_of(
                    params, node_id, &block, exit, candidate, value, above, held_above,
                )
            });
            self.accumulated_vote[node_id] = value;
            self.late_held[node_id] = held;
        }
        tally.end("undo", &block);
        Ok(())
    }

    /// Computes one node's post-undo accumulated vote and hold count from the
    /// current state and the blocks, without mutating anything. The hold count
    /// first returns to its value before `block` ([`Self::held_before`]);
    /// then the FR37 steps for that node in reverse order:
    ///
    /// - Creator, deviation victim, twin equivocator and listed late node: the
    ///   slot restores from its pre-credit snapshot (`consumed_votes` /
    ///   `consumed_votes_from_first_voted_node` / the fact block's snapshot /
    ///   the listed value), with no credit subtraction — the reset wiped the
    ///   credits. A fact or evidence block carries no transactions, so where
    ///   two of them name one node the snapshots are equal, which Tier 3
    ///   checks.
    /// - Every other node — step 4 rollback: subtract the liveness credit if it
    ///   is the candidate and was neither credit-excluded nor held; step 2
    ///   rollback: subtract the one `vote_scale` credit if the block's payload
    ///   named it (the per-target cap, DEC-176; FR51 zero-input carry-forward
    ///   skip mirrored; none for a credit-excluded or held node, which got
    ///   none).
    /// - Step 1 rollback: exact pre-image of the capped interest growth.
    #[allow(clippy::too_many_arguments)]
    fn undo_value_for(
        &self,
        params: VoteParams,
        node_id: usize,
        block: &BlockView<'_>,
        exit: Option<&BlockView<'_>>,
        snapshots: &Snapshots,
        candidate: Option<usize>,
        credit_excluded: &impl Fn(u32) -> bool,
    ) -> Result<(u32, u8), VoteEngineError> {
        let count = Self::held_before(self.late_held[node_id], block, exit, node_id)?;
        let held = count > 0;
        let snapshot = if node_id == snapshots.creator_idx {
            Some(block.consumed_votes())
        } else {
            [snapshots.victim, snapshots.twin]
                .into_iter()
                .flatten()
                .find(|(idx, _)| *idx == node_id)
                .map(|(_, value)| value)
                .or_else(|| listed(block, node_id))
        };
        if let Some(pre_credit) = snapshot {
            return Ok((Self::undo_growth_value(params, pre_credit)?, count));
        }

        let mut value = self.accumulated_vote[node_id];
        if candidate == Some(node_id) && !held && !credit_excluded(node_id as u32) {
            value = value
                .checked_sub(Self::liveness_credit(params))
                .ok_or(VoteEngineError::AccumulatedVoteUnderflow)?;
        }
        // The predicate is asked only about a node the block credited (and the
        // liveness candidate), as in the apply: the caller's reads then cover
        // exactly the block's vote targets and that candidate.
        if Self::credited(block, node_id) && !held && !credit_excluded(node_id as u32) {
            value = value
                .checked_sub(params.vote_scale.get() as u32)
                .ok_or(VoteEngineError::AccumulatedVoteUnderflow)?;
        }

        Ok((Self::undo_growth_value(params, value)?, count))
    }

    /// Checks a block's vote header fields against the current (parent) state:
    /// FR9 Tier 3 invariant I-09 (FR37, FR45; Story 6.2 D5, DEC-156). Read-only,
    /// and it reads no payload.
    ///
    /// - The creator's `consumed_votes` equals its post-interest, pre-credit value.
    /// - A normal block (`first_voted_node == creator`) carries
    ///   `consumed_votes_from_first_voted_node == 0`.
    /// - A deviation block names the creator-order top (FR38) and carries that
    ///   node's post-interest, pre-credit value.
    ///
    /// Each value is checked only where the state is authoritative. In a
    /// `complete` projection every snapshot is checked; otherwise a node's own
    /// value is checked once `is_seeded` holds for it. The top identity depends
    /// on every node's vote, so it is checked in a `complete` projection and,
    /// otherwise, only where the caller's `top_known` holds (DEC-438,
    /// DEC-442: in a window-anchored pass once every registered node's vote is
    /// known at the block's parent),
    /// which is asked only when the comparison would refuse. The normal form
    /// (`consumed_votes_from_first_voted_node == 0` when the creator is the
    /// first-voted node) reads no state, so it is checked in every case; it is
    /// also the blockchain's FR9 Tier 1 header form. Whether a normal-form
    /// block's creator is entitled (I-10) is the blockchain's check: it
    /// depends on the deviation-run state, which this crate does not know.
    ///
    /// Returns `Ok(false)` on a mismatch (exact evidence for the caller), and
    /// `Err` only for [`VoteEngineError::NotParameterized`] or an interest
    /// overflow.
    pub fn check_header(
        &self,
        block: &BlockView<'_>,
        complete: bool,
        is_seeded: impl Fn(u32) -> bool,
        top_known: impl FnOnce() -> bool,
    ) -> Result<bool, VoteEngineError> {
        let params = self.params()?;
        let snapshot =
            |node: u32| Self::apply_growth_to_value(params, self.accumulated_vote_of(node));
        let creator = block.creator();
        if (complete || is_seeded(creator)) && block.consumed_votes() != snapshot(creator)? {
            return Ok(false);
        }
        let first_voted = block.first_voted_node();
        let recorded = block.consumed_votes_from_first_voted_node();
        if first_voted == creator {
            return Ok(recorded == 0);
        }
        if self.top_creator() != Some(first_voted) && (complete || top_known()) {
            return Ok(false);
        }
        if (complete || is_seeded(first_voted)) && recorded != snapshot(first_voted)? {
            return Ok(false);
        }
        Ok(true)
    }

    /// Seeds accumulated-vote state from a balance-block snapshot (FR50).
    ///
    /// Each `NodeInfoView` entry sets `accumulated_vote[owner] = vote_count`.
    /// Un-listed nodes are left untouched. Only the FR3 pass seeds. A balance
    /// entry is a snapshot of its node at the block's position, so the
    /// blockchain's chain switch may walk back across a seeding block: its
    /// undo is identity on the seeded values (Story 6.14 D6, DEC-211).
    ///
    /// If `block` is not a balance block (payload type != 2), this is a
    /// defensive no-op. Owner ids outside `MAX_NODES` are silently skipped.
    pub fn seed_from_balance_block(&mut self, block: BlockView<'_>) {
        let Some(payload) = block.balances() else {
            return;
        };
        for entry in payload.iter() {
            let owner = entry.owner() as usize;
            if owner >= MAX_NODES {
                continue;
            }
            self.accumulated_vote[owner] = entry.vote_count();
        }
    }

    /// Returns the accumulated vote for `node_id`. Returns `0` for
    /// out-of-bounds `node_id` (defensive).
    pub fn accumulated_vote_of(&self, node_id: u32) -> u32 {
        let idx = node_id as usize;
        if idx < MAX_NODES {
            self.accumulated_vote[idx]
        } else {
            0
        }
    }

    /// Whether node `a` ranks above node `b` in the FR38 creator order:
    /// accumulated vote descending, ties by ascending node id. An
    /// out-of-bounds id ranks as a zero vote.
    pub fn ranks_above(&self, a: u32, b: u32) -> bool {
        key_above(
            (self.accumulated_vote_of(a), a),
            (self.accumulated_vote_of(b), b),
        )
    }

    /// Returns the currently expected block creator per FR38.
    ///
    /// Ordering: descending by `accumulated_vote`, tie-broken by ascending
    /// `node_id`. Zero-vote nodes are ranked too (after every non-zero node),
    /// so the all-zero bootstrap state yields node 0 and the network can
    /// start. Returns `None` only in the degenerate `MAX_NODES == 0`
    /// configuration.
    ///
    /// Pure `&self` scan, O(MAX_NODES), uncached: iterate node ids in
    /// ascending order and keep the best under the (vote_desc, node_id_asc)
    /// order — replace only on a **strictly greater** vote so ties naturally
    /// break to the lower id.
    ///
    /// Deadline and grace-period progression are deliberately **not** this
    /// crate's concern: the blockchain module (Epic 8 / FR44–FR47) owns the
    /// deadline registry and, as the grace period expands, admits the ranks
    /// `0..=k` of the same projection through
    /// [`is_creator_within_rank`](Self::is_creator_within_rank) (its
    /// `creator.rs` `admitted`, DEC-440).
    pub fn top_creator(&self) -> Option<u32> {
        let mut top: Option<(u32, u32)> = None;
        for node_id in 0..MAX_NODES {
            let key = (self.accumulated_vote[node_id], node_id as u32);
            if top.is_none_or(|best| key_above(key, best)) {
                top = Some(key);
            }
        }
        top.map(|(_, node_id)| node_id)
    }

    /// Returns the `rank`-th creator in the FR38 descending-by-vote order.
    ///
    /// `rank == 0` is equivalent to `top_creator`. `rank == 1` is the
    /// second entry, and so on. The order is total over all `MAX_NODES`
    /// slots — zero-vote nodes form its tail in ascending-id order — so
    /// `None` is returned only when `rank >= MAX_NODES`.
    ///
    /// Not cached — O(N × (rank + 1)) via repeated linear scans. Epic 8 /
    /// FR44 walks the top few ranks for grace-period expansion; profiling
    /// will determine whether a sorted-index cache is worth adding later.
    pub fn creator_at_rank(&self, rank: usize) -> Option<u32> {
        // Track the previous rank's key so we can find the next one strictly
        // after it in the sort order. `None` before the first iteration means
        // "search from the top of the ordering".
        let mut cursor: Option<(u32, u32)> = None;
        for _ in 0..=rank {
            let mut best: Option<(u32, u32)> = None;
            for node_id in 0..MAX_NODES {
                let key = (self.accumulated_vote[node_id], node_id as u32);
                // Skip candidates that come at or before the cursor in the
                // (vote_desc, node_id_asc) ordering — those are already-ranked
                // entries.
                if cursor.is_some_and(|cur| !key_above(cur, key)) {
                    continue;
                }
                // Track the greatest candidate under the same ordering.
                if best.is_none_or(|b| key_above(key, b)) {
                    best = Some(key);
                }
            }
            best?;
            cursor = best;
        }
        cursor.map(|(_, node_id)| node_id)
    }

    /// Returns whether `node_id` falls within the top-`rank` band of the
    /// FR38 creator order — `rank == 1` means "is the top creator",
    /// `rank == 2` means "top creator or second-eligible", and so on
    /// (`is_creator_within_rank(k, x)` ⇔ `creator_at_rank(r) == Some(x)` for
    /// some `r < k`).
    ///
    /// `rank == 0` denotes an empty band and always returns `false`, as do
    /// out-of-bounds `node_id` values. Zero-vote nodes are ranked (they form
    /// the ascending-id tail of the order), so at bootstrap the lowest node
    /// ids fill the band.
    ///
    /// Single O(MAX_NODES) scan with early exit: `node_id` is in the band iff
    /// fewer than `rank` nodes precede it in the (vote descending, node-id
    /// ascending) order. Intended as the frequent Epic 8 / FR44 admitted-set
    /// membership check.
    ///
    /// `rank` is a **count**, not FR47's rank index (DEC-408): ranks count
    /// from 0, and FR47's `k`-th grace expiry admits rank `k`, so the
    /// admitted set at step `k` is ranks `0..=k` — the band
    /// `is_creator_within_rank(k + 1, x)`, and FR44's "is the current
    /// creator" is `k = 0`, the band of 1. The blockchain writes that mapping
    /// once (`creator.rs` `admitted`, DEC-440); callers there use it, not
    /// this count directly.
    pub fn is_creator_within_rank(&self, rank: usize, node_id: u32) -> bool {
        let idx = node_id as usize;
        if rank == 0 || idx >= MAX_NODES {
            return false;
        }
        let own = (self.accumulated_vote[idx], node_id);
        // Count nodes strictly ahead of `node_id` in the
        // (vote_desc, node_id_asc) order; bail as soon as the band is full.
        let mut ahead = 0usize;
        for other_id in 0..MAX_NODES {
            if key_above((self.accumulated_vote[other_id], other_id as u32), own) {
                ahead += 1;
                if ahead >= rank {
                    return false;
                }
            }
        }
        true
    }

    /// Test-only helper (`cfg(test)` or the `test-oracle` feature): directly
    /// set a node's accumulated vote — downstream tests drive the apply's
    /// overflow with it (blockchain Story 8.4 review). Not part of the runtime
    /// API; `seed_from_balance_block` is the runtime seeding path.
    #[cfg(any(test, feature = "test-oracle"))]
    pub fn set_accumulated_vote_for_test(&mut self, node_id: u32, value: u32) {
        let idx = node_id as usize;
        if idx < MAX_NODES {
            self.accumulated_vote[idx] = value;
        }
    }
}

/// The FR38 creator order on `(accumulated_vote, node_id)` keys: `a` ranks
/// above `b` on a higher vote, ties by the lower id. The one statement of the
/// rule; [`VoteEngine::ranks_above`] and the rank scans use it.
fn key_above(a: (u32, u32), b: (u32, u32)) -> bool {
    a.0 > b.0 || (a.0 == b.0 && a.1 < b.1)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use moonblokz_chain_types::{
        APPROVAL_LATE_COUNT_SIZE, APPROVAL_LATE_ENTRY_SIZE, APPROVAL_M_OFFSET,
        APPROVAL_PREFIX_SIZE, BlockBuilder, BlockHeader, ComplexTransaction, NodeInfo,
        NodeTransfer, PAYLOAD_TYPE_TRANSACTION, approval_fixed_size,
    };
    use moonblokz_crypto::{Crypto, CryptoTrait, PRIVATE_KEY_SIZE};
    use moonblokz_crypto::{PUBLIC_KEY_SIZE, SIGNATURE_SIZE};

    // Test instance parameters.
    const TEST_MAX_NODES: usize = 16;
    const TEST_VOTE_SCALE: u32 = 1000;
    const TEST_VOTE_INTEREST: u8 = 50; // 5% per block, capped at vote_scale

    type TestEngine = VoteEngine<TEST_MAX_NODES>;

    fn test_vote_scale() -> NonZeroU16 {
        NonZeroU16::new(TEST_VOTE_SCALE as u16).expect("test vote scale must be non-zero")
    }

    /// Constructs a real Schnorr (BIP-340) `Crypto` instance for
    /// signing test-fixture blocks.
    fn test_crypto() -> Crypto {
        let private_key = [1u8; PRIVATE_KEY_SIZE];
        Crypto::new(private_key)
            .ok()
            .expect("test private key must be accepted by the Schnorr backend")
    }

    /// Builds a `BlockView<'a>` from the given creator + header fields +
    /// optional single transaction. `buffer` holds the serialized bytes for
    /// the lifetime of the view.
    fn make_block_view<'a>(
        creator: u32,
        consumed_votes: u32,
        first_voted_node: u32,
        consumed_votes_from_first_voted_node: u32,
        tx_bytes: Option<&[u8]>,
        buffer: &'a mut [u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        crypto: &Crypto,
    ) -> BlockView<'a> {
        let header = BlockHeader {
            version: 1,
            sequence: 0,
            creator,
            mined_amount: 0,
            payload_type: PAYLOAD_TYPE_TRANSACTION,
            consumed_votes,
            first_voted_node,
            consumed_votes_from_first_voted_node,
            previous_hash: [0u8; 32],
            signature: [0u8; SIGNATURE_SIZE],
        };
        let mut builder = BlockBuilder::new().header(header);
        if let Some(bytes) = tx_bytes {
            builder
                .add_transaction_bytes(bytes)
                .ok()
                .expect("test tx must fit in the block payload");
        }
        let block = builder
            .build_signed(crypto)
            .ok()
            .expect("test block must build with the fixture crypto handle");
        let serialized = block.serialized_bytes();
        buffer[..serialized.len()].copy_from_slice(serialized);
        BlockView::from_bytes(&buffer[..serialized.len()])
            .ok()
            .expect("just-built block must parse as BlockView")
    }

    fn make_empty_block<'a>(
        creator: u32,
        buffer: &'a mut [u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        crypto: &Crypto,
    ) -> BlockView<'a> {
        make_block_view(creator, 0, creator, 0, None, buffer, crypto)
    }

    /// Builds a balance-block `BlockView<'a>` containing the given node-info
    /// entries. `buffer` holds the serialized bytes for the lifetime of the
    /// view.
    fn make_balance_block<'a>(
        entries: &[NodeInfo],
        buffer: &'a mut [u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        crypto: &Crypto,
    ) -> BlockView<'a> {
        let header = BlockHeader {
            version: 1,
            sequence: 0,
            creator: 0,
            mined_amount: 0,
            // Left at 0 so `add_node_info` can set it to PAYLOAD_TYPE_BALANCE.
            payload_type: 0,
            consumed_votes: 0,
            first_voted_node: 0,
            consumed_votes_from_first_voted_node: 0,
            previous_hash: [0u8; 32],
            signature: [0u8; SIGNATURE_SIZE],
        };
        let mut builder = BlockBuilder::new().header(header);
        for ni in entries {
            builder
                .add_node_info(ni)
                .ok()
                .expect("test node-info must fit in the balance block payload");
        }
        // `set_max_node_id` is optional but keeps the balance header well-formed.
        builder
            .set_max_node_id(TEST_MAX_NODES as u32)
            .ok()
            .expect("set_max_node_id must succeed on a valid balance block");
        let block = builder
            .build_signed(crypto)
            .ok()
            .expect("test balance block must build with the fixture crypto handle");
        let serialized = block.serialized_bytes();
        buffer[..serialized.len()].copy_from_slice(serialized);
        BlockView::from_bytes(&buffer[..serialized.len()])
            .ok()
            .expect("just-built balance block must parse as BlockView")
    }

    /// Node-transfer tx with `vote_target = vote`, `initializer = 1`.
    fn nt_with_vote(vote: u32) -> NodeTransfer {
        let sig = [0xAA; SIGNATURE_SIZE];
        NodeTransfer::new(vote, 0, 1, 0, 100, 1, 0, &sig)
    }

    /// `init`'s field writes (`accumulated_vote` filled via `write_bytes`, the
    /// parameters written as a real `None`) must land every field in its
    /// correct default state — verified directly rather than trusted by
    /// construction. The engine starts **unparameterized**.
    ///
    /// The destructuring below is deliberately exhaustive (no `..`): adding a
    /// field to `VoteEngine` makes this test fail to *compile* until the new
    /// field is both initialized and asserted here, instead of silently
    /// leaving it unchecked. Never compare two engines byte-for-byte for this
    /// purpose: padding bytes are uninitialized, and Miri rejects reading them.
    #[test]
    fn init_sets_expected_defaults() {
        let mut slot = core::mem::MaybeUninit::<TestEngine>::uninit();
        let engine = TestEngine::init(&mut slot);

        let VoteEngine {
            accumulated_vote,
            late_held,
            params,
        } = &*engine;

        assert!(accumulated_vote.iter().all(|&v| v == 0));
        assert!(late_held.iter().all(|&h| h == 0), "nobody is held");
        assert!(params.is_none(), "a fresh engine holds no FR37 parameters");
        // All-zero order is headed by node 0 (bootstrap rule) — the queries
        // need no parameters.
        assert_eq!(engine.top_creator(), Some(0));
    }

    /// `init` must produce exactly what the by-value specification `new()`
    /// produces. Both sides are destructured exhaustively (no `..`), so a new
    /// field cannot slip past either the literal in `new()` or this
    /// comparison. Never compare the two byte-for-byte: padding is
    /// uninitialized, and Miri rejects reading it.
    #[test]
    fn init_is_equivalent_to_new() {
        let mut slot = core::mem::MaybeUninit::<TestEngine>::uninit();
        let built = TestEngine::init(&mut slot);
        let spec = TestEngine::new();

        let VoteEngine {
            accumulated_vote,
            late_held,
            params,
        } = &*built;
        let VoteEngine {
            accumulated_vote: spec_accumulated_vote,
            late_held: spec_late_held,
            params: spec_params,
        } = &spec;

        assert!(accumulated_vote == spec_accumulated_vote);
        assert!(late_held == spec_late_held);
        assert!(params == spec_params);
        assert!(*built == spec);
    }

    /// `reset` must leave a used engine indistinguishable from a freshly
    /// `init`ed one with the same parameters.
    #[test]
    fn reset_restores_fresh_defaults() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.accumulated_vote[3] = 42;
        engine.late_held[5] = 2;

        engine.reset(test_vote_scale(), TEST_VOTE_INTEREST);

        let fresh = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let VoteEngine {
            accumulated_vote,
            late_held,
            params,
        } = &engine;
        assert!(accumulated_vote.iter().all(|&v| v == 0));
        assert!(late_held.iter().all(|&h| h == 0));
        assert!(params == &fresh.params);
    }

    /// Without FR37 parameters every vote effect refuses, and refuses without
    /// touching the accumulated-vote state. The queries stay answerable.
    #[test]
    fn unparameterized_engine_refuses_vote_effects() {
        let mut slot = core::mem::MaybeUninit::<TestEngine>::uninit();
        let engine = TestEngine::init(&mut slot);
        let crypto = test_crypto();
        let mut buf_a = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let mut buf_b = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let mut buf_c = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];

        assert_eq!(
            engine.apply_block(
                make_empty_block(3, &mut buf_a, &crypto),
                |_| false,
                None,
                None
            ),
            Err(VoteEngineError::NotParameterized)
        );
        assert_eq!(
            engine.undo_block(
                make_empty_block(3, &mut buf_b, &crypto),
                |_| false,
                None,
                None
            ),
            Err(VoteEngineError::NotParameterized)
        );
        assert!(engine.accumulated_vote.iter().all(|&v| v == 0));
        assert_eq!(engine.top_creator(), Some(0));

        // Parameterizing is the one transition that makes the engine usable.
        engine.reset(test_vote_scale(), TEST_VOTE_INTEREST);
        assert!(
            engine
                .apply_block(
                    make_empty_block(3, &mut buf_c, &crypto),
                    |_| false,
                    None,
                    None
                )
                .is_ok()
        );
    }

    /// `clear` empties the working set without needing parameters — the FR3 /
    /// FR5 "clean working set" step for a node that holds no configuration.
    #[test]
    fn clear_empties_without_parameters() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.accumulated_vote[2] = 7;
        engine.late_held[4] = 1;

        engine.clear();

        assert!(engine.accumulated_vote.iter().all(|&v| v == 0));
        assert!(engine.late_held.iter().all(|&h| h == 0));
        assert!(engine.params.is_some(), "clear leaves the parameters alone");
    }

    #[test]
    fn apply_block_step1_zero_stays_zero() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(3, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        for i in 0..TEST_MAX_NODES {
            assert_eq!(engine.accumulated_vote[i], 0);
        }
    }

    #[test]
    fn apply_block_step1_interest_then_creator_reset() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 2000); // non-creator
        engine.set_accumulated_vote_for_test(5, 5000); // non-creator
        engine.set_accumulated_vote_for_test(3, 3000); // creator

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(3, &mut buf, &crypto); // creator = 3

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        // 2000 + min(floor(2000 * 50 / 1000), 1000) = 2100
        assert_eq!(engine.accumulated_vote[2], 2100);
        // 5000 + min(floor(5000 * 50 / 1000), 1000) = 5250
        assert_eq!(engine.accumulated_vote[5], 5250);
        // Creator also receives step-1 interest, then step 3 resets it to 0.
        assert_eq!(engine.accumulated_vote[3], 0);
    }

    #[test]
    fn apply_block_interest_bump_is_capped_at_vote_scale() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        // raw bump = floor(40_000 * 50 / 1000) = 2000, capped to vote_scale = 1000.
        engine.set_accumulated_vote_for_test(2, 40_000);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(3, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        assert_eq!(engine.accumulated_vote[2], 41_000);
    }

    #[test]
    fn apply_block_reports_overflow_instead_of_saturating() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, u32::MAX - 999);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(3, &mut buf, &crypto);

        let result = engine.apply_block(block, |_| false, None, None);

        assert_eq!(result, Err(VoteEngineError::AccumulatedVoteOverflow));
        assert_eq!(engine.accumulated_vote[2], u32::MAX - 999);
    }

    #[test]
    fn apply_block_step2_vote_credit() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let nt = nt_with_vote(5);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 0, 3, 0, Some(nt.as_bytes()), &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        assert_eq!(engine.accumulated_vote[5], TEST_VOTE_SCALE);
    }

    #[test]
    fn apply_block_step2_node0_permanent_target() {
        // Creator = 3 (not 0), so step 3 does NOT wipe node 0.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let nt = nt_with_vote(0);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 0, 3, 0, Some(nt.as_bytes()), &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        assert_eq!(engine.accumulated_vote[0], TEST_VOTE_SCALE);
    }

    #[test]
    fn apply_block_step2_zero_input_utxo_no_credit() {
        // Complex tx with `input_count == 0` (carry-forward) contributes no
        // vote credit even if `vote != 0`.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let complex = ComplexTransaction::new(7);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 0, 3, 0, Some(complex.as_bytes()), &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        assert_eq!(engine.accumulated_vote[7], 0);
    }

    #[test]
    fn apply_block_step3_creator_reset() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 8000);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(3, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        assert_eq!(engine.accumulated_vote[3], 0);
    }

    #[test]
    fn apply_block_creator_self_vote_does_not_retain() {
        // Creator = 3, tx votes for node 3 (self). Step 3 wipes step 2.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let nt = nt_with_vote(3);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 0, 3, 0, Some(nt.as_bytes()), &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        assert_eq!(engine.accumulated_vote[3], 0);
    }

    #[test]
    fn apply_block_deviation_penalty() {
        // Deviation block: creator = 5, first_voted_node = 2,
        // consumed_votes_from_first_voted_node = 1. Node 2 reset.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 4000);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(5, 0, 2, 1, None, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        assert_eq!(engine.accumulated_vote[2], 0);
    }

    #[test]
    fn apply_block_ordinary_block_no_deviation_penalty() {
        // Ordinary block: `first_voted_node == creator` — no deviation reset.
        // Node 4 gets the interest bump instead.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(4, 4000);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(5, 0, 5, 0, None, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        // 4000 + min(floor(4000 * 50 / 1000), 1000) = 4200
        assert_eq!(engine.accumulated_vote[4], 4200);
    }

    #[test]
    fn apply_block_deterministic_replay() {
        // Two engines fed the identical block sequence must reach identical state.
        fn run() -> [u32; TEST_MAX_NODES] {
            let crypto = test_crypto();
            let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);

            let mut buf1 = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
            let nt1 = nt_with_vote(5);
            let block1 = make_block_view(3, 0, 3, 0, Some(nt1.as_bytes()), &mut buf1, &crypto);
            engine
                .apply_block(block1, |_| false, None, None)
                .expect("apply block must succeed");

            let mut buf2 = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
            let nt2 = nt_with_vote(5);
            let block2 = make_block_view(7, 0, 7, 0, Some(nt2.as_bytes()), &mut buf2, &crypto);
            engine
                .apply_block(block2, |_| false, None, None)
                .expect("apply block must succeed");

            engine.accumulated_vote
        }

        let a = run();
        let b = run();
        assert_eq!(a, b, "identical op sequence must yield identical state");
    }

    #[test]
    fn accumulated_vote_of_out_of_bounds_returns_zero() {
        let engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        assert_eq!(engine.accumulated_vote_of(TEST_MAX_NODES as u32), 0);
        assert_eq!(engine.accumulated_vote_of(u32::MAX), 0);
    }

    // ==================================================================
    // Story 3.2 — undo_block & seed_from_balance_block
    // ==================================================================

    #[test]
    fn undo_reverses_step3_creator_reset() {
        // Post-interest value = 2000 + min(floor(2000 * 50 / 1000), 1000) = 2100.
        // The block header records that pre-reset value in `consumed_votes`.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 2000);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 2100, 3, 0, None, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[3], 0);

        // Re-parse the buffer so the view is not borrowed by the applied block.
        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");

        assert_eq!(engine.accumulated_vote[3], 2000);
    }

    #[test]
    fn undo_reverses_step2_vote_credit() {
        // Apply a block whose payload credits node 5 (via a NodeTransfer with
        // vote = 5). Undo must subtract the credit.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let nt = nt_with_vote(5);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 0, 3, 0, Some(nt.as_bytes()), &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[5], TEST_VOTE_SCALE);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");

        assert_eq!(engine.accumulated_vote[5], 0);
    }

    #[test]
    fn undo_reverses_step1_interest_values() {
        // Apply an empty block, then undo — nodes must be exactly restored.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 2000);
        engine.set_accumulated_vote_for_test(5, 5000);
        engine.set_accumulated_vote_for_test(7, 100);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        // Creator = 4 (uninhabited so step 3 is a no-op at av[4] = 0).
        let block = make_empty_block(4, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        // Post-interest values:
        assert_eq!(engine.accumulated_vote[2], 2100);
        assert_eq!(engine.accumulated_vote[5], 5250);
        assert_eq!(engine.accumulated_vote[7], 105);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");

        assert_eq!(engine.accumulated_vote[2], 2000);
        assert_eq!(engine.accumulated_vote[5], 5000);
        assert_eq!(engine.accumulated_vote[7], 100);
    }

    #[test]
    fn undo_reverses_step1_interest_non_multiple_values() {
        // Values that used to fail under the old closed-form floor inverse now
        // round-trip through the exact monotonic inverse search.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 19); // bump 0, reachable after stays 19
        engine.set_accumulated_vote_for_test(5, 21); // bump 1, reachable after is 22

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(4, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[2], 19);
        assert_eq!(engine.accumulated_vote[5], 22);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");

        assert_eq!(engine.accumulated_vote[2], 19);
        assert_eq!(engine.accumulated_vote[5], 21);
    }

    #[test]
    fn undo_reverses_step1_interest_capped_region() {
        // cap_threshold = ceil(1000^2 / 50) = 20_000 with the test params.
        // Covers the capped linear region (fast-path inverse), the exact
        // fast-path boundary (`after == cap_threshold + vote_scale`), and a
        // just-below-threshold value that must take the binary-search path.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 20_000); // at threshold: bump capped to 1000
        engine.set_accumulated_vote_for_test(5, 25_000); // inside capped region
        engine.set_accumulated_vote_for_test(7, 19_999); // below threshold: raw bump 999

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(4, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[2], 21_000);
        assert_eq!(engine.accumulated_vote[5], 26_000);
        assert_eq!(engine.accumulated_vote[7], 20_998);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");

        assert_eq!(engine.accumulated_vote[2], 20_000);
        assert_eq!(engine.accumulated_vote[5], 25_000);
        assert_eq!(engine.accumulated_vote[7], 19_999);
    }

    #[test]
    fn undo_handles_vote_interest_above_vote_scale() {
        // Degenerate config: vote_interest (255) > vote_scale (2), so
        // cap_threshold = ceil(2^2 / 255) = 1 and bump(1) = vote_scale = 2
        // exceeds the value itself. The tightened search lower bound
        // `after - bump(after)` must saturate at zero instead of underflowing.
        let scale = NonZeroU16::new(2).expect("test vote scale must be non-zero");
        let mut engine = VoteEngine::<TEST_MAX_NODES>::new_for_test(scale, 255);
        let crypto = test_crypto();

        // Reachable round trip: 1 -> 3 (bump capped at vote_scale) -> 1.
        engine.set_accumulated_vote_for_test(5, 1);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(4, &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[5], 3);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");
        assert_eq!(engine.accumulated_vote[5], 1);

        // `after = 1` is unreachable (f(0) = 0, f(1) = 3): the search must
        // report it — without underflow panic on `after - bump(after)`.
        let mut buf2 = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block2 = make_empty_block(4, &mut buf2, &crypto);
        let result = engine.undo_block(block2, |_| false, None, None);
        assert_eq!(result, Err(VoteEngineError::UnreachableInterestState));
    }

    #[test]
    fn undo_rejects_unreachable_interest_state() {
        // With bump(x) = floor(x / 20), f(1959) = 2056 and f(1960) = 2058:
        // 2057 has no pre-image under the configured growth function, so the
        // interest rollback must report it instead of guessing a nearby value.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 2057);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        make_empty_block(4, &mut buf, &crypto);
        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");

        let result = engine.undo_block(block_for_undo, |_| false, None, None);

        assert_eq!(result, Err(VoteEngineError::UnreachableInterestState));
    }

    #[test]
    fn undo_unreachable_error_leaves_state_unchanged() {
        // av[5] = 2057 has no interest pre-image; av[2] = 5000 does. The
        // preflight must reject the block before any slot (including the
        // reachable av[2]) is rewritten.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 5000);
        engine.set_accumulated_vote_for_test(5, 2057);
        let pre_state = engine.accumulated_vote;

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(4, &mut buf, &crypto);

        let result = engine.undo_block(block, |_| false, None, None);

        assert_eq!(result, Err(VoteEngineError::UnreachableInterestState));
        assert_eq!(
            engine.accumulated_vote, pre_state,
            "failed undo must not mutate state"
        );
    }

    #[test]
    fn undo_underflow_error_leaves_state_unchanged() {
        // The block's payload credits node 5, but av[5] = 500 < vote_scale, so
        // the step-2 rollback underflows. Every slot must stay untouched.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 5000);
        engine.set_accumulated_vote_for_test(5, 500);
        let pre_state = engine.accumulated_vote;

        let crypto = test_crypto();
        let nt = nt_with_vote(5);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 0, 3, 0, Some(nt.as_bytes()), &mut buf, &crypto);

        let result = engine.undo_block(block, |_| false, None, None);

        assert_eq!(result, Err(VoteEngineError::AccumulatedVoteUnderflow));
        assert_eq!(
            engine.accumulated_vote, pre_state,
            "failed undo must not mutate state"
        );
    }

    #[test]
    fn undo_reverses_deviation_penalty() {
        // Deviation block: creator = 5, first_voted_node = 3.
        // Pre-apply av[3] = 4000. Forward step 1 bumps it to 4200, the
        // post-interest, pre-credit snapshot recorded in
        // `consumed_votes_from_first_voted_node` (DEC-156), before the penalty
        // wipes it. Undo takes the interest pre-image of the snapshot: 4000.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 4000);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(5, 0, 3, 4200, None, &mut buf, &crypto);

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[3], 0);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");

        assert_eq!(engine.accumulated_vote[3], 4000);
    }

    #[test]
    fn apply_undo_round_trip_multi_block() {
        // The exact monotonic inverse supports arbitrary reachable values across
        // multiple blocks, not only values that satisfy a divisibility invariant.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 8000);
        let pre_state = engine.accumulated_vote;

        let crypto = test_crypto();
        // Block A: creator 4, empty.
        let mut buf_a = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block_a = make_empty_block(4, &mut buf_a, &crypto);
        engine
            .apply_block(block_a, |_| false, None, None)
            .expect("apply block must succeed");

        // Block B: creator 6, empty.
        let mut buf_b = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block_b = make_empty_block(6, &mut buf_b, &crypto);
        engine
            .apply_block(block_b, |_| false, None, None)
            .expect("apply block must succeed");

        // Block C: creator 8, empty.
        let mut buf_c = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block_c = make_empty_block(8, &mut buf_c, &crypto);
        engine
            .apply_block(block_c, |_| false, None, None)
            .expect("apply block must succeed");

        // Undo in reverse: C, B, A.
        let block_c_undo = BlockView::from_bytes(&buf_c[..])
            .ok()
            .expect("block C buffer must reparse");
        engine
            .undo_block(block_c_undo, |_| false, None, None)
            .expect("undo block must succeed");

        let block_b_undo = BlockView::from_bytes(&buf_b[..])
            .ok()
            .expect("block B buffer must reparse");
        engine
            .undo_block(block_b_undo, |_| false, None, None)
            .expect("undo block must succeed");

        let block_a_undo = BlockView::from_bytes(&buf_a[..])
            .ok()
            .expect("block A buffer must reparse");
        engine
            .undo_block(block_a_undo, |_| false, None, None)
            .expect("undo block must succeed");

        assert_eq!(
            engine.accumulated_vote, pre_state,
            "apply→undo round-trip must restore the pre-state"
        );
    }

    #[test]
    fn seed_from_balance_block_populates_snapshots() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let pk = [0xBBu8; PUBLIC_KEY_SIZE];
        let entries = [
            NodeInfo::new(5, 0, 2000, &pk),
            NodeInfo::new(7, 0, 5000, &pk),
            NodeInfo::new(11, 0, 100, &pk),
        ];
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_balance_block(&entries, &mut buf, &crypto);

        engine.seed_from_balance_block(block);

        assert_eq!(engine.accumulated_vote[5], 2000);
        assert_eq!(engine.accumulated_vote[7], 5000);
        assert_eq!(engine.accumulated_vote[11], 100);
        // Other slots untouched.
        for i in 0..TEST_MAX_NODES {
            if i == 5 || i == 7 || i == 11 {
                continue;
            }
            assert_eq!(engine.accumulated_vote[i], 0, "slot {i} must remain zero");
        }
    }

    #[test]
    fn seed_from_balance_block_ignores_non_balance_block() {
        // Pass a transaction block — `balances()` returns None so the seed is
        // a defensive no-op. Pre-existing state stays unchanged.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 4000);

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(3, &mut buf, &crypto);
        // Sanity: this is a transaction block, not a balance block.
        assert!(block.balances().is_none());

        engine.seed_from_balance_block(block);

        assert_eq!(engine.accumulated_vote[2], 4000);
    }

    #[test]
    fn seed_from_balance_block_bounds_checks_owner() {
        // Owner id at TEST_MAX_NODES is out of bounds — must be silently
        // skipped without panicking, and in-bounds slots stay unchanged.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 4000);

        let crypto = test_crypto();
        let pk = [0xBBu8; PUBLIC_KEY_SIZE];
        let entries = [
            NodeInfo::new(TEST_MAX_NODES as u32, 0, 9999, &pk),
            NodeInfo::new(u32::MAX, 0, 42, &pk),
        ];
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_balance_block(&entries, &mut buf, &crypto);

        engine.seed_from_balance_block(block);

        // Other slots untouched (defensive skip).
        assert_eq!(engine.accumulated_vote[2], 4000);
        for i in 0..TEST_MAX_NODES {
            if i == 2 {
                continue;
            }
            assert_eq!(engine.accumulated_vote[i], 0, "slot {i} must remain zero");
        }
    }

    // ==================================================================
    // Story 3.3 — top_creator & creator_at_rank (FR38)
    // ==================================================================

    #[test]
    fn top_creator_all_zero_bootstrap_starts_at_node_zero() {
        // Bootstrap: every accumulated vote is zero, yet the network must be
        // able to start — the order degrades to pure ascending node id, so
        // node 0 (genesis) is the expected creator and low ids fill the band.
        let engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        assert_eq!(engine.top_creator(), Some(0));
        assert_eq!(engine.creator_at_rank(0), Some(0));
        assert_eq!(engine.creator_at_rank(1), Some(1));
        assert!(engine.is_creator_within_rank(1, 0));
        assert!(!engine.is_creator_within_rank(1, 1));
        assert!(engine.is_creator_within_rank(2, 1));
    }

    #[test]
    fn top_creator_single_node_returns_that_node() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(5, 100);
        assert_eq!(engine.top_creator(), Some(5));
    }

    #[test]
    fn top_creator_returns_highest_accumulated_vote() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 100);
        engine.set_accumulated_vote_for_test(5, 300);
        engine.set_accumulated_vote_for_test(7, 200);
        assert_eq!(engine.top_creator(), Some(5));
    }

    #[test]
    fn top_creator_ties_broken_by_ascending_node_id() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        // Equal votes on nodes 2, 5, 11 — node 2 (lowest id) must win.
        engine.set_accumulated_vote_for_test(2, 500);
        engine.set_accumulated_vote_for_test(5, 500);
        engine.set_accumulated_vote_for_test(11, 500);
        assert_eq!(engine.top_creator(), Some(2));
    }

    #[test]
    fn top_creator_ranks_nonzero_vote_above_zero_vote() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        // Only node 9 is non-zero — it outranks every zero-vote node,
        // including the lower ids.
        engine.set_accumulated_vote_for_test(9, 42);
        assert_eq!(engine.top_creator(), Some(9));
    }

    #[test]
    fn top_creator_tracks_state_after_apply_block() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(5, 200);
        engine.set_accumulated_vote_for_test(7, 100);
        assert_eq!(engine.top_creator(), Some(5));

        // Apply a block where node 5 is the creator — step 3 resets av[5] to 0.
        // After apply: av[5] = 0, av[7] = 105 (interest bump). Top becomes 7.
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(5, &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");

        assert_eq!(engine.top_creator(), Some(7));
    }

    #[test]
    fn top_creator_tracks_state_after_undo_block() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 2000);
        engine.set_accumulated_vote_for_test(7, 100);
        assert_eq!(engine.top_creator(), Some(3));

        // Apply a block where node 3 is creator (resets av[3] to 0). Then
        // undo it — av[3] should be restored to 2000, and top_creator should
        // recompute back to 3.
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 2100, 3, 0, None, &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        // After apply: av[3] = 0, av[7] = 105 → top = 7.
        assert_eq!(engine.top_creator(), Some(7));

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");

        // After undo: av[3] = 2000, av[7] = 100 → top = 3 again.
        assert_eq!(engine.top_creator(), Some(3));
    }

    #[test]
    fn top_creator_tracks_state_after_seed_from_balance_block() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 100);
        assert_eq!(engine.top_creator(), Some(2));

        // Seed a balance block that reseeds node 5 with a much larger vote —
        // top should reflect node 5 afterwards.
        let crypto = test_crypto();
        let pk = [0xBBu8; PUBLIC_KEY_SIZE];
        let entries = [NodeInfo::new(5, 0, 9999, &pk)];
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_balance_block(&entries, &mut buf, &crypto);
        engine.seed_from_balance_block(block);

        assert_eq!(engine.top_creator(), Some(5));
    }

    #[test]
    fn creator_at_rank_matches_descending_order() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 100);
        engine.set_accumulated_vote_for_test(5, 300);
        engine.set_accumulated_vote_for_test(7, 200);

        assert_eq!(engine.creator_at_rank(0), Some(5)); // vote 300
        assert_eq!(engine.creator_at_rank(1), Some(7)); // vote 200
        assert_eq!(engine.creator_at_rank(2), Some(2)); // vote 100
    }

    #[test]
    fn creator_at_rank_covers_zero_vote_tail_and_ends_at_max_nodes() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 100);
        engine.set_accumulated_vote_for_test(5, 300);
        engine.set_accumulated_vote_for_test(7, 200);
        // Ranks 0-2 are the non-zero nodes; the zero-vote tail follows in
        // ascending-id order (0, 1, 3, 4, ...).
        assert_eq!(engine.creator_at_rank(3), Some(0));
        assert_eq!(engine.creator_at_rank(4), Some(1));
        assert_eq!(engine.creator_at_rank(5), Some(3));
        // The order is total over all MAX_NODES slots and ends there.
        assert_eq!(engine.creator_at_rank(TEST_MAX_NODES - 1), Some(15));
        assert_eq!(engine.creator_at_rank(TEST_MAX_NODES), None);
    }

    #[test]
    fn creator_at_rank_zero_matches_top_creator() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 100);
        engine.set_accumulated_vote_for_test(5, 500);
        engine.set_accumulated_vote_for_test(9, 500); // tied with 5, higher id

        assert_eq!(engine.creator_at_rank(0), engine.top_creator());
        // And that shared answer is the lowest-id tie-winner among the top-vote group.
        assert_eq!(engine.creator_at_rank(0), Some(5));
    }

    #[test]
    fn creator_at_rank_ties_broken_by_ascending_node_id() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 500);
        engine.set_accumulated_vote_for_test(5, 500);
        engine.set_accumulated_vote_for_test(11, 500);

        // Descending vote (all equal), tie-break ascending node id.
        assert_eq!(engine.creator_at_rank(0), Some(2));
        assert_eq!(engine.creator_at_rank(1), Some(5));
        assert_eq!(engine.creator_at_rank(2), Some(11));
        // The zero-vote tail starts right after: lowest zero-vote id is 0.
        assert_eq!(engine.creator_at_rank(3), Some(0));
    }

    #[test]
    fn is_creator_within_rank_top_band() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 100);
        engine.set_accumulated_vote_for_test(5, 300);
        engine.set_accumulated_vote_for_test(7, 200);

        // rank 1 == "is the top creator".
        assert!(engine.is_creator_within_rank(1, 5));
        assert!(!engine.is_creator_within_rank(1, 7));
        assert!(!engine.is_creator_within_rank(1, 2));
    }

    #[test]
    fn is_creator_within_rank_band_membership() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 100);
        engine.set_accumulated_vote_for_test(5, 300);
        engine.set_accumulated_vote_for_test(7, 200);

        // rank 2 band = {5, 7}.
        assert!(engine.is_creator_within_rank(2, 5));
        assert!(engine.is_creator_within_rank(2, 7));
        assert!(!engine.is_creator_within_rank(2, 2));
        // rank 3 band covers all three eligible nodes.
        assert!(engine.is_creator_within_rank(3, 2));
    }

    #[test]
    fn is_creator_within_rank_ties_follow_ascending_node_id() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 500);
        engine.set_accumulated_vote_for_test(5, 500);
        engine.set_accumulated_vote_for_test(11, 500);

        // Order under the tie-break: 2, 5, 11.
        assert!(engine.is_creator_within_rank(1, 2));
        assert!(!engine.is_creator_within_rank(1, 5));
        assert!(engine.is_creator_within_rank(2, 5));
        assert!(!engine.is_creator_within_rank(2, 11));
        assert!(engine.is_creator_within_rank(3, 11));
    }

    /// Story 6.6 AC3: `grown` is the step-1 interest `apply_block` gives a
    /// node that is neither the creator nor credited, below and above the cap.
    #[test]
    fn grown_matches_the_interest_apply_block_gives() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let below_cap = 1_234;
        let above_cap = 40_000;
        engine.set_accumulated_vote_for_test(3, below_cap);
        engine.set_accumulated_vote_for_test(4, above_cap);
        let expected = (engine.grown(below_cap), engine.grown(above_cap));
        assert_eq!(expected, (Ok(1_234 + 61), Ok(40_000 + TEST_VOTE_SCALE)));
        engine
            .apply_block(
                make_empty_block(1, &mut buf, &crypto),
                |_| false,
                None,
                None,
            )
            .expect("applies");
        assert_eq!(
            (
                Ok(engine.accumulated_vote_of(3)),
                Ok(engine.accumulated_vote_of(4))
            ),
            expected
        );
        assert_eq!(engine.grown(0), Ok(0));
        assert_eq!(
            engine.grown(u32::MAX),
            Err(VoteEngineError::AccumulatedVoteOverflow)
        );

        let mut slot = core::mem::MaybeUninit::<TestEngine>::uninit();
        let unparameterized = TestEngine::init(&mut slot);
        assert_eq!(
            unparameterized.grown(1),
            Err(VoteEngineError::NotParameterized)
        );
    }

    /// Story 6.6 AC3: `ranks_above` is the order the rank scans walk.
    #[test]
    fn ranks_above_is_the_creator_order() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 500);
        engine.set_accumulated_vote_for_test(5, 500);
        engine.set_accumulated_vote_for_test(9, 700);
        assert!(engine.ranks_above(9, 2), "higher vote");
        assert!(engine.ranks_above(2, 5), "tie: lower id");
        assert!(!engine.ranks_above(5, 2));
        assert!(!engine.ranks_above(2, 2), "strict");
        assert!(engine.ranks_above(5, 0), "non-zero above the zero tail");
        assert!(engine.ranks_above(0, 1), "zero tail by ascending id");
        assert!(
            !engine.ranks_above(TEST_MAX_NODES as u32, 1),
            "out of bounds is a zero vote"
        );
        for rank in 0..TEST_MAX_NODES - 1 {
            let a = engine.creator_at_rank(rank).expect("ranked");
            let b = engine.creator_at_rank(rank + 1).expect("ranked");
            assert!(engine.ranks_above(a, b));
        }
    }

    #[test]
    fn is_creator_within_rank_zero_vote_tail_and_out_of_bounds() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(5, 100);

        // Zero-vote nodes rank after the non-zero node in ascending-id
        // order: 5, then 0, 1, 2, 3, 4, 6, 7, 8, 9, ... — node 9 sits at
        // 0-based position 9, so it needs a band of at least 10.
        assert!(engine.is_creator_within_rank(TEST_MAX_NODES, 9));
        assert!(!engine.is_creator_within_rank(9, 9));
        assert!(engine.is_creator_within_rank(10, 9));
        // Out-of-bounds ids are never in any band.
        assert!(!engine.is_creator_within_rank(1, TEST_MAX_NODES as u32));
        assert!(!engine.is_creator_within_rank(1, u32::MAX));
    }

    #[test]
    fn is_creator_within_rank_zero_rank_is_empty_band() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(5, 100);
        // rank 0 = empty band — even the top creator is outside it.
        assert!(!engine.is_creator_within_rank(0, 5));
    }

    #[test]
    fn is_creator_within_rank_one_matches_top_creator_after_writes() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(5, 300);
        engine.set_accumulated_vote_for_test(7, 200);

        // rank-1 band membership == "is the top creator".
        assert!(engine.is_creator_within_rank(1, 5));
        assert!(!engine.is_creator_within_rank(1, 7));

        // A write that changes the top flips membership accordingly.
        engine.set_accumulated_vote_for_test(7, 400);
        assert!(engine.is_creator_within_rank(1, 7));
        assert!(!engine.is_creator_within_rank(1, 5));
    }

    #[test]
    fn is_creator_within_rank_matches_creator_at_rank() {
        // Cross-check the O(N) membership scan against the rank walk:
        // membership in the top-k band ⇔ creator_at_rank(r) hits the node
        // for some r < k.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(1, 50);
        engine.set_accumulated_vote_for_test(3, 500);
        engine.set_accumulated_vote_for_test(6, 500);
        engine.set_accumulated_vote_for_test(9, 200);

        for band in 0..=5usize {
            for node in 0..TEST_MAX_NODES {
                let expected = (0..band).any(|r| engine.creator_at_rank(r) == Some(node as u32));
                assert_eq!(
                    engine.is_creator_within_rank(band, node as u32),
                    expected,
                    "band={band} node={node}"
                );
            }
        }
    }
    // ==================================================================
    // Story 6.2 — pre-credit header snapshots, `check_header` (I-09)
    // ==================================================================

    /// Deviation block: creator 5 credited by its own transaction, first-voted
    /// node 3 credited too; both snapshots are pre-credit.
    fn deviation_with_credits<'a>(
        buf: &'a mut [u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        crypto: &Crypto,
        consumed: u32,
        recorded: u32,
    ) -> BlockView<'a> {
        let nt_self = nt_with_vote(5);
        let nt_victim = nt_with_vote(3);
        let header = BlockHeader {
            version: 1,
            sequence: 0,
            creator: 5,
            mined_amount: 0,
            payload_type: PAYLOAD_TYPE_TRANSACTION,
            consumed_votes: consumed,
            first_voted_node: 3,
            consumed_votes_from_first_voted_node: recorded,
            previous_hash: [0u8; 32],
            signature: [0u8; SIGNATURE_SIZE],
        };
        let mut builder = BlockBuilder::new().header(header);
        for nt in [&nt_self, &nt_victim] {
            builder
                .add_transaction_bytes(nt.as_bytes())
                .ok()
                .expect("test tx must fit in the block payload");
        }
        let block = builder
            .build_signed(crypto)
            .ok()
            .expect("test block must build with the fixture crypto handle");
        let serialized = block.serialized_bytes();
        buf[..serialized.len()].copy_from_slice(serialized);
        BlockView::from_bytes(&buf[..serialized.len()])
            .ok()
            .expect("just-built block must parse as BlockView")
    }

    #[test]
    fn deviation_credits_are_wiped_and_undo_restores_from_snapshots() {
        // av[3] = 4000 (top), av[5] = 2000. Snapshots: I(2000) = 2100,
        // I(4000) = 4200. Both nodes also receive a credit in the block, which
        // the reset and the penalty wipe; undo restores both exactly.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 4000);
        engine.set_accumulated_vote_for_test(5, 2000);
        engine.set_accumulated_vote_for_test(7, 300);
        let pre_state = engine.accumulated_vote;
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = deviation_with_credits(&mut buf, &crypto, 2100, 4200);
        assert_eq!(
            engine.check_header(&block, true, |_| true, || true),
            Ok(true)
        );

        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[5], 0);
        assert_eq!(engine.accumulated_vote[3], 0);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");
        assert_eq!(engine.accumulated_vote, pre_state);
    }

    #[test]
    fn penalty_applies_when_the_first_voted_node_holds_no_vote() {
        // The first-voted node starts at 0, so its snapshot is 0, but the
        // block credits it: the penalty must still wipe that credit, and undo
        // must restore 0.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = deviation_with_credits(&mut buf, &crypto, 0, 0);
        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[3], 0);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");
        assert_eq!(engine.accumulated_vote[3], 0);
        assert_eq!(engine.accumulated_vote[5], 0);
    }

    #[test]
    fn creator_self_credit_round_trips_through_undo() {
        // A normal block whose own transaction credits its creator: the reset
        // wipes the credit; undo must not subtract it from the snapshot.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 2000);
        let crypto = test_crypto();
        let nt = nt_with_vote(3);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 2100, 3, 0, Some(nt.as_bytes()), &mut buf, &crypto);
        assert_eq!(
            engine.check_header(&block, true, |_| true, || true),
            Ok(true)
        );
        engine
            .apply_block(block, |_| false, None, None)
            .expect("apply block must succeed");
        assert_eq!(engine.accumulated_vote[3], 0);

        let block_for_undo = BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo");
        engine
            .undo_block(block_for_undo, |_| false, None, None)
            .expect("undo block must succeed");
        assert_eq!(engine.accumulated_vote[3], 2000);
    }

    #[test]
    fn check_header_rejects_each_inconsistent_field() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 4000);
        engine.set_accumulated_vote_for_test(5, 2000);
        let crypto = test_crypto();
        let all = |_| true;

        // Normal block: wrong value; own credits counted (old definition);
        // non-zero deviation field.
        let nt = nt_with_vote(3);
        for (consumed, recorded) in [(2000, 0), (5200, 0), (4200, 1)] {
            let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
            let block = make_block_view(
                3,
                consumed,
                3,
                recorded,
                Some(nt.as_bytes()),
                &mut buf,
                &crypto,
            );
            assert_eq!(
                engine.check_header(&block, true, all, || true),
                Ok(false),
                "{consumed}/{recorded}"
            );
        }
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 4200, 3, 0, Some(nt.as_bytes()), &mut buf, &crypto);
        assert_eq!(engine.check_header(&block, true, all, || true), Ok(true));

        // Deviation block: the creator's own credit counted (AR-005); a wrong
        // first-voted snapshot; a first-voted node that is not the top.
        for (consumed, recorded) in [(3100, 4200), (2100, 5200)] {
            let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
            let block = deviation_with_credits(&mut buf, &crypto, consumed, recorded);
            assert_eq!(
                engine.check_header(&block, true, all, || true),
                Ok(false),
                "{consumed}/{recorded}"
            );
        }
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(7, 0, 5, 2100, None, &mut buf, &crypto);
        assert_eq!(engine.check_header(&block, true, all, || true), Ok(false));
        // ... which a partial projection cannot judge: only seeded values count.
        assert_eq!(
            engine.check_header(&block, false, |n| n == 5, || false),
            Ok(true)
        );
        assert_eq!(
            engine.check_header(&block, false, |_| false, || false),
            Ok(true)
        );
        // DEC-438: once every vote is known the partial projection judges the
        // top too, and a seeded snapshot that matches does not save it.
        assert_eq!(
            engine.check_header(&block, false, |n| n == 5, || true),
            Ok(false)
        );
    }

    #[test]
    fn check_header_asks_whether_the_top_is_known_only_to_refuse() {
        // DEC-438: `top_known` is evaluated only when the first-voted node is
        // not the top, so a valid deviation never pays for it.
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 4000);
        engine.set_accumulated_vote_for_test(5, 2000);
        let crypto = test_crypto();
        let asked = core::cell::Cell::new(0u32);
        let known = || {
            asked.set(asked.get() + 1);
            true
        };
        // Node 3 leads: a deviation naming it, with its snapshot, holds.
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(7, 0, 3, 4200, None, &mut buf, &crypto);
        assert_eq!(
            engine.check_header(&block, false, |_| false, known),
            Ok(true)
        );
        assert_eq!(asked.get(), 0);
        // Naming node 5 (not the top): refused where the top is known, and
        // trusted where it is not.
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(7, 0, 5, 2100, None, &mut buf, &crypto);
        assert_eq!(
            engine.check_header(&block, false, |_| false, known),
            Ok(false)
        );
        assert_eq!(asked.get(), 1);
        assert_eq!(
            engine.check_header(&block, false, |_| false, || false),
            Ok(true)
        );
        // A complete projection judges the top whatever the predicate says,
        // and does not ask it (review P8).
        let asked_before = asked.get();
        assert_eq!(
            engine.check_header(&block, true, |_| true, || false),
            Ok(false)
        );
        assert_eq!(
            engine.check_header(&block, true, |_| true, known),
            Ok(false)
        );
        assert_eq!(asked.get(), asked_before, "not asked when complete");
    }

    #[test]
    fn check_header_skips_unseeded_values_in_a_partial_projection() {
        // A window-anchored pass: the creator is unseeded, so its value is not
        // judged; the normal form still is.
        let engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(4, 9999, 4, 0, None, &mut buf, &crypto);
        assert_eq!(
            engine.check_header(&block, false, |_| false, || false),
            Ok(true)
        );
        assert_eq!(
            engine.check_header(&block, true, |_| false, || true),
            Ok(false)
        );
        let mut buf2 = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block2 = make_block_view(4, 9999, 4, 1, None, &mut buf2, &crypto);
        assert_eq!(
            engine.check_header(&block2, false, |_| false, || false),
            Ok(false)
        );
    }

    #[test]
    fn check_header_reports_interest_overflow_only_where_it_judges() {
        // The creator's interest step overflows: an error where the value is
        // judged, and no evaluation at all for an unseeded node in a partial
        // projection (the `&&` short-circuits before the snapshot).
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, u32::MAX - 10);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(3, 0, 3, 0, None, &mut buf, &crypto);
        assert_eq!(
            engine.check_header(&block, true, |_| true, || true),
            Err(VoteEngineError::AccumulatedVoteOverflow)
        );
        assert_eq!(
            engine.check_header(&block, false, |_| false, || false),
            Ok(true)
        );
    }

    #[test]
    fn check_header_requires_parameters() {
        let mut slot = core::mem::MaybeUninit::<TestEngine>::uninit();
        let engine = TestEngine::init(&mut slot);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(3, &mut buf, &crypto);
        assert_eq!(
            engine.check_header(&block, true, |_| true, || true),
            Err(VoteEngineError::NotParameterized)
        );
    }

    // ===================================================================
    // FR72 twin reset and credit drop (Story 6.13, DEC-279)
    // ===================================================================

    /// A penalty-only twin fact block by `creator` (normal header) naming the
    /// equivocator `c` with `snapshot`.
    fn make_twin_fact_block<'a>(
        creator: u32,
        consumed_votes: u32,
        c: u32,
        snapshot: u32,
        buffer: &'a mut [u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        crypto: &Crypto,
    ) -> BlockView<'a> {
        use moonblokz_chain_types::{HEADER_SIZE, TWIN_FACT_SIZE, write_twin_fact};
        let mut proof_buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let proof = make_empty_block(c, &mut proof_buf, crypto);
        let mut builder = BlockBuilder::new().header(BlockHeader {
            version: 1,
            sequence: 9,
            creator,
            mined_amount: 0,
            payload_type: 0,
            consumed_votes,
            first_voted_node: creator,
            consumed_votes_from_first_voted_node: 0,
            previous_hash: [0u8; 32],
            signature: [0u8; SIGNATURE_SIZE],
        });
        let payload = builder
            .twin_fact_payload_mut(TWIN_FACT_SIZE)
            .ok()
            .expect("a fact block fits");
        write_twin_fact(
            payload,
            &proof.serialized_bytes()[..HEADER_SIZE],
            &[0u8; 32],
            snapshot,
        )
        .ok()
        .expect("the fact payload writes");
        let block = builder
            .build_signed(crypto)
            .ok()
            .expect("the fact block builds");
        let serialized = block.serialized_bytes();
        buffer[..serialized.len()].copy_from_slice(serialized);
        BlockView::from_bytes(&buffer[..serialized.len()])
            .ok()
            .expect("just-built fact block must parse")
    }

    fn reparsed(buf: &[u8; moonblokz_chain_types::MAX_BLOCK_SIZE]) -> BlockView<'_> {
        BlockView::from_bytes(&buf[..])
            .ok()
            .expect("buffer must still parse for undo")
    }

    #[test]
    fn a_twin_fact_block_resets_the_equivocator_and_undo_restores_it() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 3000);
        engine.set_accumulated_vote_for_test(5, 4000);
        engine.set_accumulated_vote_for_test(7, 1234);
        let before = engine.accumulated_vote;
        let crypto = test_crypto();
        let snapshot = engine.grown(4000).unwrap();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_twin_fact_block(
            2,
            engine.grown(3000).unwrap(),
            5,
            snapshot,
            &mut buf,
            &crypto,
        );
        engine
            .apply_block(block, |_| false, None, None)
            .expect("applies");
        assert_eq!(engine.accumulated_vote[5], 0, "the twin reset");
        assert_eq!(engine.accumulated_vote[2], 0, "the creator reset");
        assert_eq!(
            engine.accumulated_vote[7],
            engine.grown(1234).unwrap(),
            "interest only"
        );
        engine
            .undo_block(reparsed(&buf), |_| false, None, None)
            .expect("undoes");
        assert_eq!(engine.accumulated_vote, before);
    }

    #[test]
    fn a_fact_block_whose_creator_is_the_equivocator_round_trips() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(5, 4000);
        let before = engine.accumulated_vote;
        let crypto = test_crypto();
        let grown = engine.grown(4000).unwrap();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_twin_fact_block(5, grown, 5, grown, &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, None, None)
            .expect("applies");
        assert_eq!(engine.accumulated_vote[5], 0);
        engine
            .undo_block(reparsed(&buf), |_| false, None, None)
            .expect("undoes");
        assert_eq!(engine.accumulated_vote, before);
    }

    #[test]
    fn a_credit_excluded_target_gets_no_credit_and_undo_subtracts_none() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 2000);
        engine.set_accumulated_vote_for_test(4, 2000);
        let before = engine.accumulated_vote;
        let crypto = test_crypto();
        let excluded = |node: u32| node == 4;
        for (vote, credited) in [(3, true), (4, false)] {
            let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
            engine.accumulated_vote = before;
            let nt = nt_with_vote(vote);
            let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
            let block = make_block_view(1, 0, 1, 0, Some(nt.as_bytes()), &mut buf, &crypto);
            engine
                .apply_block(block, excluded, None, None)
                .expect("applies");
            let interest_only = engine.grown(2000).unwrap();
            let expected = if credited {
                interest_only + TEST_VOTE_SCALE
            } else {
                interest_only
            };
            assert_eq!(
                engine.accumulated_vote[vote as usize], expected,
                "vote for {vote}"
            );
            engine
                .undo_block(reparsed(&buf), excluded, None, None)
                .expect("undoes");
            assert_eq!(engine.accumulated_vote, before, "vote for {vote}");
        }
    }

    /// The predicate is part of the preflight: an excluded target near
    /// `u32::MAX` applies (no credit, no overflow), the same block without the
    /// exclusion fails and changes nothing.
    #[test]
    fn the_credit_drop_is_part_of_the_preflight() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), 0);
        engine.set_accumulated_vote_for_test(4, u32::MAX - 10);
        engine.set_accumulated_vote_for_test(3, 77);
        let before = engine.accumulated_vote;
        let crypto = test_crypto();
        let nt = nt_with_vote(4);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(1, 0, 1, 0, Some(nt.as_bytes()), &mut buf, &crypto);
        assert_eq!(
            engine.apply_block(block, |_| false, None, None),
            Err(VoteEngineError::AccumulatedVoteOverflow)
        );
        assert_eq!(engine.accumulated_vote, before, "nothing applied");
        engine
            .apply_block(reparsed(&buf), |node| node == 4, None, None)
            .expect("no credit, no overflow");
        assert_eq!(engine.accumulated_vote[4], u32::MAX - 10);
    }

    /// The undo asks the credit predicate only about a node the block
    /// credited, as the apply's preflight does (code review P5): the caller's
    /// confirm reads cover exactly the block's vote targets.
    #[test]
    fn undo_asks_the_predicate_only_about_credited_nodes() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 2000);
        let crypto = test_crypto();
        let nt = nt_with_vote(3);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_block_view(1, 0, 1, 0, Some(nt.as_bytes()), &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, None, None)
            .expect("applies");
        let asked = core::cell::Cell::new(0u32);
        let stray = core::cell::Cell::new(false);
        engine
            .undo_block(
                reparsed(&buf),
                |node| {
                    asked.set(asked.get() + 1);
                    stray.set(stray.get() || node != 3);
                    false
                },
                None,
                None,
            )
            .expect("undoes");
        assert!(!stray.get(), "only the credited node");
        assert_eq!(asked.get(), 2, "once in the preflight, once in the commit");
    }

    // --- Story 7.2: the per-target credit cap (DEC-176) and the liveness credit (DEC-178) ---

    /// A transaction block with one node transfer per entry of `votes`.
    fn make_votes_block<'a>(
        creator: u32,
        consumed_votes: u32,
        first_voted_node: u32,
        consumed_votes_from_first_voted_node: u32,
        votes: &[u32],
        buffer: &'a mut [u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        crypto: &Crypto,
    ) -> BlockView<'a> {
        let mut builder = BlockBuilder::new().header(BlockHeader {
            version: 1,
            sequence: 0,
            creator,
            mined_amount: 0,
            payload_type: PAYLOAD_TYPE_TRANSACTION,
            consumed_votes,
            first_voted_node,
            consumed_votes_from_first_voted_node,
            previous_hash: [0u8; 32],
            signature: [0u8; SIGNATURE_SIZE],
        });
        for &vote in votes {
            builder
                .add_transaction_bytes(nt_with_vote(vote).as_bytes())
                .ok()
                .expect("test tx must fit in the block payload");
        }
        let block = builder
            .build_signed(crypto)
            .ok()
            .expect("test block must build");
        let serialized = block.serialized_bytes();
        buffer[..serialized.len()].copy_from_slice(serialized);
        BlockView::from_bytes(&buffer[..serialized.len()])
            .ok()
            .expect("just-built block must parse")
    }

    #[test]
    fn a_node_named_by_several_transactions_gets_one_credit_and_undo_removes_one() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 2000);
        let before = engine.accumulated_vote;
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_votes_block(1, 0, 1, 0, &[3, 3, 3, 5], &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, None, None)
            .expect("applies");
        // 2000 + 5 % interest, then exactly one credit however many name it.
        assert_eq!(engine.accumulated_vote[3], 2100 + TEST_VOTE_SCALE);
        assert_eq!(engine.accumulated_vote[5], TEST_VOTE_SCALE);
        engine
            .undo_block(reparsed(&buf), |_| false, None, None)
            .expect("undoes");
        assert_eq!(engine.accumulated_vote, before);
    }

    #[test]
    fn a_creator_naming_itself_twice_still_ends_at_zero() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_votes_block(1, 0, 1, 0, &[1, 1, 2], &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, None, None)
            .expect("applies");
        assert_eq!(engine.accumulated_vote[1], 0);
        assert_eq!(engine.accumulated_vote[2], TEST_VOTE_SCALE);
        engine
            .undo_block(reparsed(&buf), |_| false, None, None)
            .expect("undoes");
        assert_eq!(engine.accumulated_vote, [0; TEST_MAX_NODES]);
    }

    #[test]
    fn the_liveness_credit_goes_to_the_candidate_and_undo_removes_it() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(7, 100);
        let before = engine.accumulated_vote;
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_votes_block(1, 0, 1, 0, &[7], &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, Some(7), None)
            .expect("applies");
        // F = ⌈1000 / 50⌉ = 20, after interest (105) and the one credit.
        assert_eq!(engine.accumulated_vote[7], 105 + TEST_VOTE_SCALE + 20);
        engine
            .undo_block(reparsed(&buf), |_| false, Some(7), None)
            .expect("undoes");
        assert_eq!(engine.accumulated_vote, before);
    }

    #[test]
    fn the_liveness_credit_is_the_smallest_vote_that_earns_interest() {
        // F = ⌈vs / vi⌉ rounds up: at vs 1000, vi 30 it is 34 (33 would earn 0).
        let mut engine = TestEngine::new_for_test(test_vote_scale(), 30);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(1, &mut buf, &crypto);
        engine
            .apply_block(block, |_| false, Some(4), None)
            .expect("applies");
        assert_eq!(engine.accumulated_vote[4], 34);
        assert_eq!(engine.grown(34), Ok(35));
    }

    #[test]
    fn the_liveness_credit_skips_every_excluded_candidate() {
        let crypto = test_crypto();
        let check = |engine: &mut TestEngine,
                     block: BlockView<'_>,
                     undo: BlockView<'_>,
                     excluded: &dyn Fn(u32) -> bool,
                     candidate: u32,
                     expect: u32| {
            let before = engine.accumulated_vote;
            engine
                .apply_block(block, excluded, Some(candidate), None)
                .expect("applies");
            assert_eq!(engine.accumulated_vote[candidate as usize], expect);
            engine
                .undo_block(undo, excluded, Some(candidate), None)
                .expect("undoes");
            assert_eq!(engine.accumulated_vote, before, "exact undo");
        };
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let (mut a, mut b) = (
            [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
            [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        );
        // The creator of `s` itself.
        make_empty_block(2, &mut a, &crypto);
        make_empty_block(2, &mut b, &crypto);
        check(&mut engine, reparsed(&a), reparsed(&b), &|_| false, 2, 0);
        // The originally-top node a deviation block penalizes (DEC-342): it
        // stays at the 0 the penalty set. Its snapshot is its post-interest value.
        engine.set_accumulated_vote_for_test(3, 400);
        make_block_view(5, 0, 3, 420, None, &mut a, &crypto);
        make_block_view(5, 0, 3, 420, None, &mut b, &crypto);
        check(&mut engine, reparsed(&a), reparsed(&b), &|_| false, 3, 0);
        // The equivocator a fact block resets (snapshot = post-interest value).
        make_twin_fact_block(5, 0, 3, 420, &mut a, &crypto);
        make_twin_fact_block(5, 0, 3, 420, &mut b, &crypto);
        check(&mut engine, reparsed(&a), reparsed(&b), &|_| false, 3, 0);
        // A credit-excluded candidate (the FR72 drop; the late-node hold later).
        make_empty_block(2, &mut a, &crypto);
        make_empty_block(2, &mut b, &crypto);
        check(
            &mut engine,
            reparsed(&a),
            reparsed(&b),
            &|node| node == 3,
            3,
            420,
        );
        // A candidate beyond the roster capacity.
        let before = engine.accumulated_vote;
        engine
            .apply_block(reparsed(&a), |_| false, Some(TEST_MAX_NODES as u32), None)
            .expect("applies");
        engine
            .undo_block(reparsed(&b), |_| false, Some(TEST_MAX_NODES as u32), None)
            .expect("undoes");
        assert_eq!(engine.accumulated_vote, before);
        // `vote_interest = 0`: no interest and no liveness credit.
        let mut flat = TestEngine::new_for_test(test_vote_scale(), 0);
        check(&mut flat, reparsed(&a), reparsed(&b), &|_| false, 3, 0);
    }

    #[test]
    fn a_liveness_credit_that_would_overflow_fails_closed() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        // Interest is capped at one `vote_scale`, so this grows to `u32::MAX − 10`
        // and the 20-point credit overflows.
        engine.set_accumulated_vote_for_test(4, u32::MAX - 1010);
        let before = engine.accumulated_vote;
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let block = make_empty_block(1, &mut buf, &crypto);
        assert_eq!(
            engine.apply_block(block, |_| false, Some(4), None),
            Err(VoteEngineError::AccumulatedVoteOverflow)
        );
        assert_eq!(engine.accumulated_vote, before, "nothing applied");
    }

    // ---- Story 7.7: the late-node reset and hold (DEC-184, DEC-337, DEC-338, DEC-344, DEC-346) ----

    /// An approval evidence block by `creator` (normal form) listing `late`
    /// `(node_id, vote)` entries in order: one signer (`m = 1`) and a
    /// placeholder aggregate — the engine reads only the late list.
    fn make_evidence_block<'a>(
        creator: u32,
        late: &[(u32, u32)],
        buffer: &'a mut [u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        crypto: &Crypto,
    ) -> BlockView<'a> {
        let header = BlockHeader {
            version: 1,
            sequence: 0,
            creator,
            mined_amount: 0,
            payload_type: PAYLOAD_TYPE_APPROVAL,
            consumed_votes: 0,
            first_voted_node: creator,
            consumed_votes_from_first_voted_node: 0,
            previous_hash: [0u8; 32],
            signature: [0u8; SIGNATURE_SIZE],
        };
        let fixed = approval_fixed_size(1, 1);
        let mut builder = BlockBuilder::new().header(header);
        let payload = builder
            .approval_payload_mut(fixed + APPROVAL_LATE_ENTRY_SIZE * late.len())
            .ok()
            .expect("the evidence fits");
        payload.fill(0);
        payload[APPROVAL_M_OFFSET] = 1;
        payload[APPROVAL_PREFIX_SIZE] = 0b1;
        // Schnorr's aggregate leads with its big-endian signer count; a BLS
        // aggregate's bytes are not framed.
        payload[APPROVAL_PREFIX_SIZE + 1..APPROVAL_PREFIX_SIZE + 3]
            .copy_from_slice(&1u16.to_be_bytes());
        payload[fixed - APPROVAL_LATE_COUNT_SIZE..fixed]
            .copy_from_slice(&(late.len() as u16).to_le_bytes());
        for (i, (id, vote)) in late.iter().enumerate() {
            let at = fixed + APPROVAL_LATE_ENTRY_SIZE * i;
            payload[at..at + 4].copy_from_slice(&id.to_le_bytes());
            payload[at + 4..at + 8].copy_from_slice(&vote.to_le_bytes());
        }
        let block = builder
            .build_signed(crypto)
            .ok()
            .expect("the evidence block builds");
        let serialized = block.serialized_bytes();
        buffer[..serialized.len()].copy_from_slice(serialized);
        BlockView::from_bytes(&buffer[..serialized.len()])
            .ok()
            .expect("just-built evidence block must parse as BlockView")
    }

    /// A transaction block by `creator` whose one transaction votes for `vote`.
    fn make_vote_block<'a>(
        creator: u32,
        vote: u32,
        buffer: &'a mut [u8; moonblokz_chain_types::MAX_BLOCK_SIZE],
        crypto: &Crypto,
    ) -> BlockView<'a> {
        let nt = nt_with_vote(vote);
        make_block_view(creator, 0, creator, 0, Some(nt.as_bytes()), buffer, crypto)
    }

    /// AC4 (DEC-344): an evidence block resets every node it lists — `u` first,
    /// with a credit gained after its deviation — and the undo restores each
    /// from its listed value. An id beyond `MAX_NODES` is ignored and a
    /// duplicate entry opens one hold; an unlisted node only grows.
    #[test]
    fn an_evidence_block_resets_its_listed_nodes_and_the_undo_restores_them() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 1000);
        engine.set_accumulated_vote_for_test(7, 4000);
        engine.set_accumulated_vote_for_test(9, 300);
        let (votes, holds) = (engine.accumulated_vote, engine.late_held);
        let grown = |v| engine.grown(v).expect("grows");
        let late = [
            (2, grown(1000)),
            (7, grown(4000)),
            (99, 5),
            (7, grown(4000)),
        ];

        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let e = make_evidence_block(5, &late, &mut buf, &crypto);
        engine
            .apply_block(e, |_| false, None, None)
            .expect("applies");
        assert_eq!(engine.accumulated_vote[2], 0, "u reset");
        assert_eq!(engine.accumulated_vote[7], 0, "listed node reset");
        assert_eq!(engine.accumulated_vote[9], 315, "unlisted node grows 5 %");
        assert_eq!(engine.late_held[2], 1);
        assert_eq!(engine.late_held[7], 1, "a duplicate entry opens one hold");
        assert_eq!(
            engine.late_held.iter().map(|&h| u32::from(h)).sum::<u32>(),
            2,
            "nobody else is held, the creator included"
        );

        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let e = make_evidence_block(5, &late, &mut buf, &crypto);
        engine.undo_block(e, |_| false, None, None).expect("undoes");
        assert_eq!(engine.accumulated_vote, votes);
        assert_eq!(engine.late_held, holds);
    }

    /// AC5 (DEC-344): only an evidence block opens a hold — not a deviation
    /// block, whose first-voted node it resets, nor a twin fact block, whose
    /// equivocator it resets, nor a normal block.
    #[test]
    fn only_an_evidence_block_opens_a_hold() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(2, 4000);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let deviation = make_block_view(5, 0, 2, grown_of(4000), None, &mut buf, &crypto);
        engine
            .apply_block(deviation, |_| false, None, None)
            .expect("applies");
        assert_eq!(engine.accumulated_vote[2], 0, "the deviation penalty");
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let normal = make_vote_block(4, 3, &mut buf, &crypto);
        engine
            .apply_block(normal, |_| false, None, None)
            .expect("applies");
        engine.set_accumulated_vote_for_test(6, 500);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let fact = make_twin_fact_block(5, 0, 6, grown_of(500), &mut buf, &crypto);
        engine
            .apply_block(fact, |_| false, None, None)
            .expect("applies");
        assert_eq!(engine.accumulated_vote[6], 0, "the twin reset");
        assert!(engine.late_held.iter().all(|&h| h == 0));
    }

    /// The post-interest value of `av` under the test parameters.
    fn grown_of(av: u32) -> u32 {
        TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST)
            .grown(av)
            .expect("grows")
    }

    /// AC5: a held node gets no step-2 credit and no liveness credit; an
    /// unheld neighbour gets both. The FR72 predicate is not asked about the
    /// held node.
    #[test]
    fn a_held_node_gets_no_credit_and_no_liveness_credit() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let e = make_evidence_block(5, &[(7, 0)], &mut buf, &crypto);
        engine
            .apply_block(e, |_| false, None, None)
            .expect("applies");

        let asked = core::cell::Cell::new(false);
        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let held = make_vote_block(4, 7, &mut buf, &crypto);
        engine
            .apply_block(
                held,
                |node| {
                    asked.set(asked.get() || node == 7);
                    false
                },
                Some(7),
                None,
            )
            .expect("applies");
        assert_eq!(
            engine.accumulated_vote[7], 0,
            "held: no credit, no liveness"
        );
        assert!(!asked.get(), "a held node's credit needs no FR72 read");

        let mut buf = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        let free = make_vote_block(4, 8, &mut buf, &crypto);
        engine
            .apply_block(free, |_| false, Some(8), None)
            .expect("applies");
        let f = TEST_VOTE_SCALE.div_ceil(u32::from(TEST_VOTE_INTEREST));
        assert_eq!(engine.accumulated_vote[8], TEST_VOTE_SCALE + f);
    }

    /// AC5 / DEC-346: the exit ends a hold after the block's own credits
    /// (they read the count before it), so the next block credits again; the
    /// undo of each step is exact, the exit restoring the hold first.
    #[test]
    fn the_exit_releases_the_hold_after_its_blocks_credits() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let mut b1 = [0u8; moonblokz_chain_types::MAX_BLOCK_SIZE];
        engine
            .apply_block(
                make_evidence_block(5, &[(7, 0)], &mut b1, &crypto),
                |_| false,
                None,
                None,
            )
            .expect("applies");
        let after_e = (engine.accumulated_vote, engine.late_held);

        // Block `e + L`: still held for its credits, released after them.
        let (mut b2, mut b3) = ([0u8; MAX_BLOCK_SIZE_T], [0u8; MAX_BLOCK_SIZE_T]);
        let last = make_vote_block(4, 7, &mut b2, &crypto);
        let exit = make_evidence_block(5, &[(7, 0)], &mut b3, &crypto);
        engine
            .apply_block(last, |_| false, None, Some(exit))
            .expect("applies");
        assert_eq!(engine.accumulated_vote[7], 0, "still held at e + L");
        assert_eq!(engine.late_held[7], 0, "released");
        let after_last = (engine.accumulated_vote, engine.late_held);

        // Block `e + L + 1`: credited.
        let mut b4 = [0u8; MAX_BLOCK_SIZE_T];
        engine
            .apply_block(
                make_vote_block(4, 7, &mut b4, &crypto),
                |_| false,
                None,
                None,
            )
            .expect("applies");
        assert_eq!(engine.accumulated_vote[7], TEST_VOTE_SCALE);

        let mut b5 = [0u8; MAX_BLOCK_SIZE_T];
        engine
            .undo_block(
                make_vote_block(4, 7, &mut b5, &crypto),
                |_| false,
                None,
                None,
            )
            .expect("undoes");
        assert_eq!((engine.accumulated_vote, engine.late_held), after_last);
        let (mut b6, mut b7) = ([0u8; MAX_BLOCK_SIZE_T], [0u8; MAX_BLOCK_SIZE_T]);
        let last = make_vote_block(4, 7, &mut b6, &crypto);
        let exit = make_evidence_block(5, &[(7, 0)], &mut b7, &crypto);
        engine
            .undo_block(last, |_| false, None, Some(exit))
            .expect("undoes");
        assert_eq!((engine.accumulated_vote, engine.late_held), after_e);
    }

    const MAX_BLOCK_SIZE_T: usize = moonblokz_chain_types::MAX_BLOCK_SIZE;

    /// AC5: a node listed by two evidence blocks within `L` is counted twice
    /// and released one hold at a time; it stays held until the second ends.
    #[test]
    fn overlapping_holds_are_released_one_at_a_time() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        for creator in [5, 6] {
            let mut buf = [0u8; MAX_BLOCK_SIZE_T];
            engine
                .apply_block(
                    make_evidence_block(creator, &[(7, 0)], &mut buf, &crypto),
                    |_| false,
                    None,
                    None,
                )
                .expect("applies");
        }
        assert_eq!(engine.late_held[7], 2);
        for (exit_creator, held_after) in [(5, 1), (6, 0)] {
            let (mut b1, mut b2) = ([0u8; MAX_BLOCK_SIZE_T], [0u8; MAX_BLOCK_SIZE_T]);
            let block = make_vote_block(4, 7, &mut b1, &crypto);
            let exit = make_evidence_block(exit_creator, &[(7, 0)], &mut b2, &crypto);
            engine
                .apply_block(block, |_| false, None, Some(exit))
                .expect("applies");
            assert_eq!(engine.accumulated_vote[7], 0, "still held for this block");
            assert_eq!(engine.late_held[7], held_after);
        }
        let mut buf = [0u8; MAX_BLOCK_SIZE_T];
        engine
            .apply_block(
                make_vote_block(4, 7, &mut buf, &crypto),
                |_| false,
                None,
                None,
            )
            .expect("applies");
        assert_eq!(engine.accumulated_vote[7], TEST_VOTE_SCALE);
    }

    /// AC5: an exit releasing a hold that was never opened — and an undo of an
    /// evidence block whose hold is not open — refuses with
    /// `HoldCountOutOfRange` and changes nothing.
    #[test]
    fn an_unopened_hold_refuses_atomically() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(3, 2000);
        let before = (engine.accumulated_vote, engine.late_held);
        let crypto = test_crypto();
        let (mut b1, mut b2) = ([0u8; MAX_BLOCK_SIZE_T], [0u8; MAX_BLOCK_SIZE_T]);
        let block = make_vote_block(4, 3, &mut b1, &crypto);
        let exit = make_evidence_block(5, &[(7, 0)], &mut b2, &crypto);
        assert_eq!(
            engine.apply_block(block, |_| false, None, Some(exit)),
            Err(VoteEngineError::HoldCountOutOfRange)
        );
        assert_eq!((engine.accumulated_vote, engine.late_held), before);
        let mut buf = [0u8; MAX_BLOCK_SIZE_T];
        let e = make_evidence_block(5, &[(7, 0)], &mut buf, &crypto);
        assert_eq!(
            engine.undo_block(e, |_| false, None, None),
            Err(VoteEngineError::HoldCountOutOfRange)
        );
        assert_eq!((engine.accumulated_vote, engine.late_held), before);
    }

    /// AR-021's accepted residual (DEC-337), pinned: the hold leaves the
    /// creator order alone, so while every vote is 0 a held node with the
    /// lowest id still heads it.
    #[test]
    fn a_held_node_still_heads_an_all_zero_order() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        let crypto = test_crypto();
        let mut buf = [0u8; MAX_BLOCK_SIZE_T];
        let e = make_evidence_block(5, &[(0, 0)], &mut buf, &crypto);
        engine
            .apply_block(e, |_| false, None, None)
            .expect("applies");
        assert_eq!(engine.late_held[0], 1, "node 0 held");
        assert!(engine.accumulated_vote.iter().all(|&v| v == 0));
        assert_eq!(engine.top_creator(), Some(0), "held, yet on top");
    }

    /// This thread's log lines while `run` runs; none without the `logging`
    /// feature.
    fn heard(run: impl FnOnce()) -> std::vec::Vec<std::string::String> {
        std::thread_local! {
            static LINES: core::cell::RefCell<std::vec::Vec<std::string::String>> =
                const { core::cell::RefCell::new(std::vec::Vec::new()) };
        }
        #[cfg(feature = "logging")]
        {
            struct Capture;
            impl log::Log for Capture {
                fn enabled(&self, _: &log::Metadata) -> bool {
                    true
                }
                fn log(&self, record: &log::Record) {
                    let line = std::format!("{} {}", record.level(), record.args());
                    LINES.with(|lines| lines.borrow_mut().push(line));
                }
                fn flush(&self) {}
            }
            let _ = log::set_logger(&Capture);
            log::set_max_level(log::LevelFilter::Trace);
        }
        LINES.with(|lines| lines.borrow_mut().clear());
        run();
        LINES.with(|lines| lines.take())
    }

    /// `lines` in a build with records, none in one without.
    fn records(lines: &[std::string::String]) -> &[std::string::String] {
        if cfg!(feature = "logging") {
            lines
        } else {
            &[]
        }
    }

    fn hex(hash: &[u8]) -> std::string::String {
        hash.iter().map(|b| std::format!("{b:02x}")).collect()
    }

    /// Builds a block into the buffer and returns its length.
    type Build<'a> = &'a dyn Fn(&mut [u8; MAX_BLOCK_SIZE_T]) -> usize;

    /// FR64 (DEC-654): applying and undoing a block writes a line for each node
    /// it moves by more than interest and one closing line; the check before
    /// the pass that writes tells nothing.
    fn steps_told(
        engine: &mut TestEngine,
        block: Build<'_>,
        exit: Option<Build<'_>>,
        liveness: Option<u32>,
        want: &[(usize, &str)],
    ) {
        let (mut a, mut b) = ([0u8; MAX_BLOCK_SIZE_T], [0u8; MAX_BLOCK_SIZE_T]);
        let len = block(&mut a);
        let exit_len = exit.map(|exit| exit(&mut b));
        let view = || BlockView::from_bytes(&a[..len]).ok().expect("parses");
        let exit = || exit_len.map(|len| BlockView::from_bytes(&b[..len]).ok().expect("parses"));
        let before = engine.accumulated_vote;
        let sum = |votes: &[u32]| votes.iter().map(|v| u64::from(*v)).sum::<u64>();
        let nodes = |votes: &[u32]| votes.iter().filter(|v| **v > 0).count();
        let name = std::format!("{}:{}", view().sequence(), hex(&view().hash()));
        let up = heard(|| {
            engine
                .apply_block(view(), |_| false, liveness, exit())
                .expect("applies");
        });
        let after = engine.accumulated_vote;
        let down = heard(|| {
            engine
                .undo_block(view(), |_| false, liveness, exit())
                .expect("undoes");
        });
        assert_eq!(engine.accumulated_vote, before);
        let lines = |dir: &str, from: &[u32], to: &[u32]| {
            let mut lines: std::vec::Vec<_> = want
                .iter()
                .map(|(node, step)| {
                    std::format!(
                        "TRACE vote node={node} step={step} before={} after={}",
                        from[*node],
                        to[*node]
                    )
                })
                .collect();
            lines.push(std::format!(
                "TRACE votes dir={dir} block={name} nodes={} before={} after={}",
                nodes(to),
                sum(from),
                sum(to)
            ));
            lines
        };
        assert_eq!(up, records(&lines("apply", &before, &after)));
        assert_eq!(down, records(&lines("undo", &after, &before)));
    }

    #[test]
    fn the_vote_steps_are_told() {
        let crypto = &test_crypto();
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        for (node, vote) in [(1, 500), (2, 1000), (3, 2000), (4, 3000), (9, 700)] {
            engine.set_accumulated_vote_for_test(node, vote);
        }
        // A credit to 4, liveness to 1; 9 only grows. 5 creates with no vote.
        steps_told(
            &mut engine,
            &|buf| make_vote_block(5, 4, buf, crypto).serialized_bytes().len(),
            None,
            Some(1),
            &[(1, "liveness"), (4, "credit")],
        );
        // Both to one node, and a creator with votes.
        let grown = grown_of(2000);
        let nt = nt_with_vote(4);
        steps_told(
            &mut engine,
            &|buf| {
                make_block_view(3, grown, 3, 0, Some(nt.as_bytes()), buf, crypto)
                    .serialized_bytes()
                    .len()
            },
            None,
            Some(4),
            &[(3, "creator"), (4, "credit+liveness")],
        );
        // A deviation's penalty. The creator's own credit is wiped.
        let nt = nt_with_vote(3);
        steps_told(
            &mut engine,
            &|buf| {
                make_block_view(
                    3,
                    grown,
                    2,
                    grown_of(1000),
                    Some(nt.as_bytes()),
                    buf,
                    crypto,
                )
                .serialized_bytes()
                .len()
            },
            None,
            None,
            &[(2, "penalty"), (3, "creator")],
        );
        steps_told(
            &mut engine,
            &|buf| {
                make_twin_fact_block(5, 0, 4, grown_of(3000), buf, crypto)
                    .serialized_bytes()
                    .len()
            },
            None,
            None,
            &[(4, "twin")],
        );
        let late = |buf: &mut [u8; MAX_BLOCK_SIZE_T]| {
            make_evidence_block(5, &[(4, grown_of(3000))], buf, crypto)
                .serialized_bytes()
                .len()
        };
        steps_told(&mut engine, &late, None, None, &[(4, "late")]);
        // The hold's end, when nothing else moves the node.
        let mut buf = [0u8; MAX_BLOCK_SIZE_T];
        let evidence = make_evidence_block(5, &[(4, grown_of(3000))], &mut buf, crypto);
        engine
            .apply_block(evidence, |_| false, None, None)
            .expect("applies");
        steps_told(
            &mut engine,
            &|buf| make_vote_block(5, 4, buf, crypto).serialized_bytes().len(),
            Some(&late),
            None,
            &[(4, "hold-end")],
        );
    }

    /// A refused block writes nothing: the check comes before the pass.
    #[test]
    fn a_refused_block_tells_no_vote_step() {
        let mut engine = TestEngine::new_for_test(test_vote_scale(), TEST_VOTE_INTEREST);
        engine.set_accumulated_vote_for_test(1, 5000);
        engine.set_accumulated_vote_for_test(4, u32::MAX);
        let crypto = test_crypto();
        let mut buf = [0u8; MAX_BLOCK_SIZE_T];
        let block = make_vote_block(1, 2, &mut buf, &crypto);
        let lines = heard(|| {
            assert!(engine.apply_block(block, |_| false, None, None).is_err());
        });
        assert!(lines.is_empty(), "{lines:?}");
    }
}
