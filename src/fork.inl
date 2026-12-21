// The initial tree already includes primary, lexical and early alternate rows.
// Credit each matching row once, even with no spare capacity. Only missing
// children compete for new rows. Keep physical additions separate from reuse.
// (Promoted W64 accounting + rate_planner without raw_cal: retains self-damped
// scaled fork_pred_by_row[row] = raw * fork_gain_scale.)
const int cap=std::min({limit+1,16,MAX_VERIFY_ROWS});
const int32_t* chains[]={top2_tok,top2_next,next2,next3};
// The price table has entries for zero through fifteen proposals. A chained
// replay can expose more slots, but no fork can grow beyond sixteen rows.
const int fork_slots = std::min(slots_n, 15);
auto conf=draft_width::choose_n(cf,dsp,top2_tok,top2_gap,VOCAB_SIZE,0,fork_slots,fork_slots);
if (use_cal) calibrate(conf);
// Single-pass gaps have physical stride B even on a five-row replay.
// Merged chains and carried tails were already repacked to slots_n.
const int gap_stride = (b1_stride && !used_carry && slots_n < B) ? B : slots_n;
constexpr int W4_MAX_SLOTS=2*DSPARK_MAX_BLOCK;
int parent[W4_MAX_SLOTS]{},depth[W4_MAX_SLOTS]{},forks=0,main_row=0;
double reach=1.,gain[W4_MAX_SLOTS]{},expected=1.;
auto credit_fork = [&](int row, double raw) {
    // The acceptance walk uses the same 64-bit mask on long copy trees.
    if (row < 0 || row >= 64 || (fork_mask & (1ull << row))) return;
    fork_mask |= 1ull << row;
    const double p_cal = raw * fork_gain_scale;
    fork_pred_by_row[row] = p_cal;
    expected += p_cal;
};
auto fork_gain = [&](int i, int d) {
    if (!d) return gain[i];
    const double gap = std::clamp(double(gaps_all[(d-1)*gap_stride+i]), 0., 10.);
    return gain[i] * (1. / (1. + std::exp(.9 - .59*gap)));
};
for(int i=0;i<fork_slots;i++){
    parent[i]=-1;
    int next=-1,alt=-1;
    for(int j=main_row+1;j<M;j++)if(hs.parent[j]==main_row){
        if(hs.tokens[j]==dsp[i])next=j;
        if(hs.tokens[j]==top2_tok[i])alt=j;
    }
    if(top2_tok[i]!=dsp[i] && (next>=0 || alt>=0)) {
        parent[i]=main_row;
        const double raw=reach*conf.branch_value[i]/.75;
        // Wave 66 Pando: Gumbel-coupled residual branch ranking at T > 0.
        // Drafter applied tapered gc*T*G; target verifier applies full 1.0*T*G.
        static const bool pando_on = [] {
            const char* v = std::getenv("DSV41_PANDO_GUMBEL");
            return v && *v && std::atoi(v) != 0;
        }();
        double raw_pando = raw;
        if (pando_on && temperature > 0.f && top2_tok[i] >= 0 && top2_tok[i] < VOCAB_SIZE) {
            const double g1 = aldrise_dsv41::coupled::noise_host(seed, uint32_t(pos + 2 + i), uint32_t(dsp[i]));
            const double g2 = aldrise_dsv41::coupled::noise_host(seed, uint32_t(pos + 2 + i), uint32_t(top2_tok[i]));
            const double gc_i = std::max(0.58, 0.80 - 0.04 * std::min(i, 5));
            const double resid = double(temperature) * (1.0 - gc_i) * (g2 - g1);
            raw_pando = std::min(0.95, raw * std::exp(std::clamp(0.55 * resid, -1.5, 1.5)));
        }
        gain[i]=raw_pando;
        if(alt>=0){
            parent[i]=alt;depth[i]=1;++forks;
            credit_fork(alt, raw);
            // Follow the already materialized part of this alternate path.
            // Matching is by parent AND token. No new row or marginal cost.
            while (depth[i] <= params.fork_depth && depth[i] < 4 &&
                   i + depth[i] < fork_slots) {
                const int d = depth[i], tok = chains[d][i];
                if (tok < 0 || tok >= VOCAB_SIZE) break;
                int child = -1;
                for (int j = parent[i] + 1; j < M; ++j) {
                    if (hs.parent[j] == parent[i] && hs.tokens[j] == tok) {
                        child = j;
                        break;
                    }
                }
                if (child < 0) break;
                gain[i] = fork_gain(i, d);
                credit_fork(child, gain[i]);
                parent[i] = child;
                ++depth[i];
            }
        }
    }
    if(next<0)break;
    reach*=conf.primary_prob[i];expected+=reach;main_row=next;
}
// Price the existing tree once. Carry forward the actual increments paid
// by this loop. Long copies may exceed the cost table and need no expansion.
if (M < cap) {
    static const double fork_cost_frac = [] {
        const char* v = std::getenv("DSV41_FORK_COST_FRAC");
        const double f = (v && *v) ? std::atof(v) : 0.35;
        return f > 0.05 && f <= 1.0 ? f : 0.35;
    }();
    static const double fork_cost_frac_t1 = [] {
        const char* v = std::getenv("DSV41_FORK_COST_FRAC_T1");
        const double f = (v && *v) ? std::atof(v) : -1.0;
        return f > 0.05 && f <= 1.0 ? f : -1.0;
    }();
    const double sibling_frac = temperature > 0.f && fork_cost_frac_t1 > 0.
                                ? fork_cost_frac_t1 : fork_cost_frac;
    const double continuation_frac = std::min(1., sibling_frac + 0.30);
    static const bool spec_incl_draft_f = [] {
        const char* v = std::getenv("DSV41_B1_SPEC_INCLUDES_DRAFT");
        return !(v && *v && std::atoi(v) == 0);
    }();
    const double d_ms_fork = (!spec_incl_draft_f && !used_carry) ? double(unified_cm.draft_ms) : 0.0;
    double plan_ms = (use_cal ? double(cf_step_ms[M-1])
                              : draft_width::base_ms + draft_width::extra_ms[M-1]) + d_ms_fork;
    while (M < cap && plan_ms > 0. && std::isfinite(plan_ms)) {
        const double delta_ms = use_cal ? double(cf_step_ms[M]) - cf_step_ms[M-1]
                                         : draft_width::extra_ms[M] - draft_width::extra_ms[M-1];
        if (delta_ms < 0. || !std::isfinite(delta_ms)) break;
        int best = -1;
        double best_rate = expected / plan_ms;  // Stopping is always an option.
        double win_raw = 0., win_cost = 0.;
        for (int i = 0; i < fork_slots; ++i) {
            const int d = depth[i];
            if (parent[i] < 0 || d > params.fork_depth || d >= 4 ||
                (d == 0 && forks >= 3) || i + d >= fork_slots) continue;
            const int tok = chains[d][i];
            if (tok < 0 || tok >= VOCAB_SIZE) continue;
            const double raw = fork_gain(i, d);
            const double p = raw * fork_gain_scale;
            if (p < fork_min_p_floor) continue;
            const double cost = delta_ms * (d == 0 ? sibling_frac : continuation_frac);
            const double rate = (expected + p) / (plan_ms + cost);
            if (rate > best_rate) {  // Strict improvement, first slot wins ties.
                best = i;
                best_rate = rate;
                win_raw = raw;
                win_cost = cost;
            }
        }
        if (best < 0) break;
        const int before = M;
        const int child = add_tree_child(parent[best], chains[depth[best]][best]);
        if (child < 0) break;
        if (depth[best]++ == 0) ++forks;
        parent[best] = child;
        gain[best] = win_raw;
        if (M > before) plan_ms += win_cost;
        credit_fork(child, win_raw);
    }
}
