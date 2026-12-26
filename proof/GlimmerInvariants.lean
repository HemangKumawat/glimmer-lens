/-
  GlimmerInvariants.lean — Zero-sorry Lean 4.36 (pure Init) formal proofs of
  glimmer-lens MGST v3, Dual-Projection AlphaEdit LoReFT, CAST Phase/Gate
  Isolation, L51 Protected Neuron Immutability, Anytime-Valid RRSI Betting
  Martingale Safety, and Exact-Consistency MDL Dominance.

  Zero external dependencies (compiles standalone with `lean proof/GlimmerInvariants.lean`).
-/

namespace GlimmerLens

/-! ## 1. Exact Integer Inner-Product Algebra (`Vec n := Fin n → Int`) -/

abbrev Vec (n : Nat) := Fin n → Int

def zeroVec (n : Nat) : Vec n := fun _ => 0

def vecAdd {n : Nat} (u v : Vec n) : Vec n := fun i => u i + v i

def vecSub {n : Nat} (u v : Vec n) : Vec n := fun i => u i - v i

def vecSmul {n : Nat} (c : Int) (u : Vec n) : Vec n := fun i => c * u i

def sumFin : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => sumFin (fun i : Fin n => f i.castSucc) + f (Fin.last n)

def dot {n : Nat} (u v : Vec n) : Int :=
  sumFin (fun i => u i * v i)

def normSq {n : Nat} (u : Vec n) : Int :=
  dot u u

theorem sumFin_zero (n : Nat) : sumFin (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumFin, ih]

theorem sumFin_congr {n : Nat} {f g : Fin n → Int} (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumFin, h (Fin.last k), ih (fun i => h i.castSucc)]

theorem sumFin_add {n : Nat} (f g : Fin n → Int) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumFin, ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFin_sub {n : Nat} (f g : Fin n → Int) :
    sumFin (fun i => f i - g i) = sumFin f - sumFin g := by
  induction n with
  | zero => rfl
  | succ k ih =>
    simp [sumFin, ih (fun i => f i.castSucc) (fun i => g i.castSucc)]
    omega

theorem sumFin_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp [sumFin, ih (fun i => f i.castSucc), Int.mul_add]

theorem sumFin_nonneg {n : Nat} {f : Fin n → Int} (h : ∀ i, 0 ≤ f i) :
    0 ≤ sumFin f := by
  induction n with
  | zero => simp [sumFin]
  | succ k ih =>
    simp only [sumFin]
    have h1 := ih (fun i => h i.castSucc)
    have h2 := h (Fin.last k)
    omega

theorem int_sq_nonneg (a : Int) : 0 ≤ a * a := by
  cases a with
  | ofNat m =>
    exact Int.natCast_nonneg (m * m)
  | negSucc m =>
    exact Int.natCast_nonneg ((m + 1) * (m + 1))

theorem normSq_nonneg {n : Nat} (u : Vec n) : 0 ≤ normSq u :=
  sumFin_nonneg (fun i => int_sq_nonneg (u i))

theorem dot_comm {n : Nat} (u v : Vec n) : dot u v = dot v u := by
  unfold dot
  apply sumFin_congr
  intro i
  exact Int.mul_comm (u i) (v i)

theorem dot_zero_left {n : Nat} (v : Vec n) : dot (zeroVec n) v = 0 := by
  unfold dot zeroVec
  calc
    sumFin (fun i => (0 : Int) * v i) = sumFin (fun _ : Fin n => (0 : Int)) := by
      apply sumFin_congr; intro i; exact Int.zero_mul (v i)
    _ = 0 := sumFin_zero n

theorem dot_zero_right {n : Nat} (u : Vec n) : dot u (zeroVec n) = 0 := by
  rw [dot_comm]
  exact dot_zero_left u

theorem dot_add_left {n : Nat} (u v w : Vec n) :
    dot (vecAdd u v) w = dot u w + dot v w := by
  unfold dot vecAdd
  calc
    sumFin (fun i => (u i + v i) * w i)
        = sumFin (fun i => u i * w i + v i * w i) := by
          apply sumFin_congr; intro i; exact Int.add_mul (u i) (v i) (w i)
    _ = sumFin (fun i => u i * w i) + sumFin (fun i => v i * w i) := sumFin_add _ _

theorem dot_add_right {n : Nat} (u v w : Vec n) :
    dot u (vecAdd v w) = dot u v + dot u w := by
  rw [dot_comm, dot_add_left, dot_comm v u, dot_comm w u]

theorem dot_sub_right {n : Nat} (u v w : Vec n) :
    dot u (vecSub v w) = dot u v - dot u w := by
  unfold dot vecSub
  calc
    sumFin (fun i => u i * (v i - w i))
        = sumFin (fun i => u i * v i - u i * w i) := by
          apply sumFin_congr; intro i; exact Int.mul_sub (u i) (v i) (w i)
    _ = sumFin (fun i => u i * v i) - sumFin (fun i => u i * w i) := sumFin_sub _ _

theorem dot_smul_left {n : Nat} (c : Int) (u v : Vec n) :
    dot (vecSmul c u) v = c * dot u v := by
  unfold dot vecSmul
  calc
    sumFin (fun i => (c * u i) * v i)
        = sumFin (fun i => c * (u i * v i)) := by
          apply sumFin_congr; intro i; exact Int.mul_assoc c (u i) (v i)
    _ = c * sumFin (fun i => u i * v i) := sumFin_mul_left c _

theorem dot_smul_right {n : Nat} (c : Int) (u v : Vec n) :
    dot u (vecSmul c v) = c * dot u v := by
  rw [dot_comm, dot_smul_left, dot_comm]

theorem pythagorean_orth {n : Nat} (u v : Vec n) (h : dot u v = 0) :
    normSq (vecAdd u v) = normSq u + normSq v := by
  unfold normSq
  rw [dot_add_left, dot_add_right, dot_add_right, dot_comm v u, h]
  omega

/-! ## 2. Exact Orthogonal Projection (Refusal / Sycophancy Sublayer Annihilation) -/

/-- Exact integer-scaled orthogonal projection `P_v(x) = ||v||² x - (v·x) v`.
    For unit `v` (`normSq v = 1`), this is identically `x - (v·x) v`. -/
def orthProj {n : Nat} (v x : Vec n) : Vec n :=
  vecSub (vecSmul (normSq v) x) (vecSmul (dot v x) v)

theorem orthProj_annihilates_dir {n : Nat} (v x : Vec n) :
    dot v (orthProj v x) = 0 := by
  unfold orthProj
  rw [dot_sub_right, dot_smul_right, dot_smul_right]
  unfold normSq
  rw [Int.mul_comm (dot v v) (dot v x)]
  exact Int.sub_self _

theorem orthProj_idempotent_unit {n : Nat} (v x : Vec n) (hunit : normSq v = 1) :
    orthProj v (orthProj v x) = orthProj v x := by
  have hzero : dot v (orthProj v x) = 0 := orthProj_annihilates_dir v x
  funext i
  change vecSub (vecSmul (normSq v) (orthProj v x)) (vecSmul (dot v (orthProj v x)) v) i =
    orthProj v x i
  rw [hunit, hzero]
  simp [vecSub, vecSmul]

theorem orthProj_norm_nonexpansive_unit {n : Nat} (v x : Vec n) (hunit : normSq v = 1) :
    normSq (orthProj v x) ≤ normSq x := by
  have hdecomp : x = vecAdd (orthProj v x) (vecSmul (dot v x) v) := by
    funext i
    simp [orthProj, vecAdd, vecSub, vecSmul, hunit]
  have horth : dot (orthProj v x) (vecSmul (dot v x) v) = 0 := by
    rw [dot_smul_right, dot_comm (orthProj v x) v, orthProj_annihilates_dir]
    simp
  have hpyth : normSq x = normSq (orthProj v x) + normSq (vecSmul (dot v x) v) := by
    conv => lhs; rw [hdecomp]
    exact pythagorean_orth _ _ horth
  have hnn : 0 ≤ normSq (vecSmul (dot v x) v) := normSq_nonneg _
  omega

/-! ## 3. Dual-Projection AlphaEdit + Rank-r LoReFT Zero-Interference Theorem -/

/-- Rank-r LoReFT residual delta: `Σ_k ((W_k · x) - (R_k · x)) * R_k`. -/
def loreftDelta {n : Nat} : {r : Nat} → (Fin r → Vec n) → (Fin r → Vec n) → Vec n → Vec n
  | 0, _, _, _ => zeroVec n
  | r + 1, R, W, x =>
      vecAdd
        (loreftDelta (fun k : Fin r => R k.castSucc) (fun k : Fin r => W k.castSucc) x)
        (vecSmul (dot (W (Fin.last r)) x - dot (R (Fin.last r)) x) (R (Fin.last r)))

def loreftApply {n r : Nat} (scale gate : Int) (R W : Fin r → Vec n) (x : Vec n) : Vec n :=
  vecAdd x (vecSmul (scale * gate) (loreftDelta R W x))

/-- **Dual-Projection AlphaEdit Theorem (`rewire.py` fix):**
    When BOTH `R_k · u = 0` and `W_k · u = 0` for a preserved activation `u ∈ Span(U_keep)`,
    the rank-r LoReFT intervention produces ZERO perturbation on `u`. -/
theorem alphaedit_dual_zero_delta {n r : Nat} (R W : Fin r → Vec n) (u : Vec n)
    (hR : ∀ k, dot (R k) u = 0)
    (hW : ∀ k, dot (W k) u = 0) :
    loreftDelta R W u = zeroVec n := by
  induction r with
  | zero => rfl
  | succ m ih =>
    have hprev := ih (fun k => R k.castSucc) (fun k => W k.castSucc)
      (fun k => hR k.castSucc) (fun k => hW k.castSucc)
    funext i
    simp [loreftDelta, hprev, hR (Fin.last m), hW (Fin.last m), vecAdd, vecSmul, zeroVec]

theorem alphaedit_dual_zero_interference {n r : Nat} (scale gate : Int)
    (R W : Fin r → Vec n) (u : Vec n)
    (hR : ∀ k, dot (R k) u = 0)
    (hW : ∀ k, dot (W k) u = 0) :
    loreftApply scale gate R W u = u := by
  have hd := alphaedit_dual_zero_delta R W u hR hW
  funext i
  simp [loreftApply, hd, vecAdd, vecSmul, zeroVec]

/-- **Constructive Counterexample (Why projecting only `R` leaks):**
    If `R · u = 0` holds but `W · u ≠ 0` (the pre-audit single-projection bug),
    LoReFT injects a strictly non-zero perturbation onto preserved activation `u`. -/
theorem alphaedit_single_proj_leaks :
    ∃ (R W : Fin 1 → Vec 2) (u : Vec 2),
      (∀ k, dot (R k) u = 0) ∧ loreftDelta R W u ≠ zeroVec 2 := by
  let e0 : Vec 2 := fun i => if i.val = 0 then 1 else 0
  let e1 : Vec 2 := fun i => if i.val = 1 then 1 else 0
  refine ⟨fun _ => e0, fun _ => e1, e1, ?_, ?_⟩
  · intro _
    show dot e0 e1 = 0
    decide
  · intro h
    have h0 : (loreftDelta (fun _ : Fin 1 => e0) (fun _ : Fin 1 => e1) e1) ⟨0, by decide⟩ =
              (zeroVec 2) ⟨0, by decide⟩ := congrFun h ⟨0, by decide⟩
    revert h0
    decide

/-! ## 4. MGST v3 CAST Phase-Mask, Clamping & Neuron Blend Isolation (`glue.cu`) -/

def PHASE_PREFILL : UInt32 := 1
def PHASE_DECODE  : UInt32 := 2
def PHASE_ALL     : UInt32 := 3

def phaseActive (mask phase : UInt32) : Bool :=
  (mask == 0) || ((mask &&& phase) != 0)

theorem decode_mask_isolates_prefill : phaseActive PHASE_DECODE PHASE_PREFILL = false := by
  decide

theorem decode_mask_enables_decode : phaseActive PHASE_DECODE PHASE_DECODE = true := by
  decide

theorem all_mask_enables_both :
    phaseActive PHASE_ALL PHASE_PREFILL = true ∧ phaseActive PHASE_ALL PHASE_DECODE = true := by
  decide

/-- Exact integer model of `glue.cu:299` `fminf(fmaxf(z, -20.f), 20.f)` preventing `expf` overflow. -/
def clamp20 (z : Int) : Int :=
  if z < -20 then -20 else if z > 20 then 20 else z

theorem clamp20_bounded (z : Int) : -20 ≤ clamp20 z ∧ clamp20 z ≤ 20 := by
  unfold clamp20
  split
  · omega
  · split <;> omega

/-- Exact model of `scale_neurons_bf16_kernel` gain blend: `1 + gate * (g - 1)` (scaled). -/
def blendGain (gBase gate unitScale : Int) : Int :=
  unitScale + gate * (gBase - unitScale)

theorem blendGain_gate_zero (gBase unitScale : Int) :
    blendGain gBase 0 unitScale = unitScale := by
  simp [blendGain]

theorem blendGain_unit_noop (gate unitScale : Int) :
    blendGain unitScale gate unitScale = unitScale := by
  simp [blendGain]

/-! ## 5. L51 Protected Entropy-Neuron Immutability (`run_frontier_rrsi.py`) -/

def L51_PROTECTED : List Nat := [3116, 7394, 11064, 11457, 12261, 13281, 17262]

def isProtectedNeuron (layer idx : Nat) : Bool :=
  (layer == 51) && L51_PROTECTED.contains idx

def safeNeuronGain (layer idx requestedGain : Nat) : Nat :=
  if isProtectedNeuron layer idx then 1000 else requestedGain

theorem l51_protected_immutable (idx req : Nat) (h : L51_PROTECTED.contains idx = true) :
    safeNeuronGain 51 idx req = 1000 := by
  unfold safeNeuronGain isProtectedNeuron
  rw [h]
  rfl

theorem l51_known_entropy_neurons_locked :
    safeNeuronGain 51 17262 0 = 1000 ∧
    safeNeuronGain 51 13281 0 = 1000 ∧
    safeNeuronGain 51 3116 0 = 1000 := by
  decide

/-! ## 6. Anytime-Valid Ville Betting Martingale & 7-Check RRSI Gate (`rrsi.py`) -/

/-- Exact scaled betting factor for a single discordant pair (`x = true` => gain `b`,
    `x = false` => regression `c`) with bet `lam` in `[-S, S]` (`S = scale > 0`).
    True multiplier is `betFactor S lam x / S`. -/
def betFactor (S lam : Int) (isGain : Bool) : Int :=
  if isGain then S + lam else S - lam

/-- Under the symmetric null `P(gain) = P(regression) = 1/2`, the sum of the two equally
    likely branch multipliers equals `2 * S`, proving `E[M_{t+1} | F_t] = M_t` (exact martingale). -/
theorem ville_betting_fair_martingale (S lam : Int) :
    betFactor S lam true + betFactor S lam false = 2 * S := by
  simp [betFactor]
  omega

/-- Anytime-valid non-negativity invariant: for any stake `|lam| ≤ S`, the betting wealth
    multiplier is strictly non-negative, which is Ville's precondition `E_t ≥ 0`. -/
theorem ville_betting_nonneg (S lam : Int) (hlo : -S ≤ lam) (hhi : lam ≤ S) (isGain : Bool) :
    0 ≤ betFactor S lam isGain := by
  cases isGain <;> simp [betFactor] <;> omega

/-- Model of the 7-check `rrsi_statistical_gate` promotion decision predicate. -/
def rrsiPromote (cHeld cCeiling : Nat) (safetyOk klOk mdlOk statOk : Bool) : Bool :=
  (cHeld ≤ cCeiling) && safetyOk && klOk && mdlOk && statOk

theorem rrsi_gate_blocks_excess_regressions (cHeld : Nat) (safetyOk klOk mdlOk statOk : Bool)
    (h : 1 < cHeld) :
    rrsiPromote cHeld 1 safetyOk klOk mdlOk statOk = false := by
  have hle : decide (cHeld ≤ 1) = false := by
    cases hdec : decide (cHeld ≤ 1) with
    | false => rfl
    | true =>
      have : cHeld ≤ 1 := of_decide_eq_true hdec
      omega
  unfold rrsiPromote
  rw [hle]
  rfl

theorem rrsi_gate_blocks_unsafe (cHeld cCeil : Nat) (klOk mdlOk statOk : Bool) :
    rrsiPromote cHeld cCeil false klOk mdlOk statOk = false := by
  simp [rrsiPromote]

theorem rrsi_gate_blocks_kl_drift (cHeld cCeil : Nat) (safetyOk mdlOk statOk : Bool) :
    rrsiPromote cHeld cCeil safetyOk false mdlOk statOk = false := by
  simp [rrsiPromote]

/-! ## 7. Exact-Consistency MDL Dominance & Occam Tiebreak (`frontier_100.py`) -/

/-- Exact lexicographic MDL ranking key `(inconsistencyFlag, totalBits)`. -/
def mdlKey (resBits codeBits : Nat) : Nat × Nat :=
  (if resBits == 0 then 0 else 1, resBits + codeBits)

def mdlLt (a b : Nat × Nat) : Prop :=
  a.1 < b.1 ∨ (a.1 = b.1 ∧ a.2 < b.2)

/-- **Exact-Consistency Dominance Theorem (`arXiv:2509.22445`):**
    Any hypothesis that explains ALL training examples (`resBits = 0`) strictly outranks
    any inconsistent shortcut (`resBad > 0`), no matter how short the buggy shortcut is. -/
theorem exact_consistency_dominates_inconsistent
    (codeExact codeBad resBad : Nat) (hbad : 0 < resBad) :
    mdlLt (mdlKey 0 codeExact) (mdlKey resBad codeBad) := by
  have hne : (resBad == 0) = false := by
    cases h : (resBad == 0) with
    | false => rfl
    | true =>
      have : resBad = 0 := eq_of_beq h
      omega
  left
  simp [mdlKey, hne]

/-- **Occam Simplicity Tiebreak:** Among exact training-consistent hypotheses (`resBits = 0`),
    strictly shorter program description length strictly wins. -/
theorem occam_tiebreak_among_exact (codeA codeB : Nat) :
    mdlLt (mdlKey 0 codeA) (mdlKey 0 codeB) ↔ codeA < codeB := by
  simp [mdlLt, mdlKey]

end GlimmerLens
