// W11-A: reuse calibrated draft confidence and a cost in ms per routed row.
// Grow the alternate path with the best incremental expected tokens/ms.
// Non-neural SAM extensions retain priority. No branch changes the target.
//
// W11-A changes vs live fork.inl:
//   * Online per-request fork calibration: `fork_gain_scale` is updated from
//     observed accepted-fork rows / predicted fork probability.  When the
//     confidence model over-predicts forks (e.g. flat prose), the scale
//     shrinks and low-probability rows are pruned; when forks pay
//     (code/JSON), the scale stays near 1 and rows are kept.
//   * The hard 0.15/0.12 floors are lowered to `fork_min_p_floor` (default
//     0.06) so the exact rate*cost economic rule decides.  The caller
//     initializes `fork_gain_scale`, `fork_min_p_floor`, and `fork_pred_step`.
//   * Per-row predictions are accumulated into `fork_pred_step` so the
//     caller can update `fork_gain_scale` after the verify walk.
const int cap=std::min({limit+1,16,MAX_VERIFY_ROWS});
const int32_t* chains[]={top2_tok,top2_next,next2,next3};
auto conf=draft_width::choose_n(cf,dsp,top2_tok,top2_gap,VOCAB_SIZE,0,slots_n,slots_n);
if (use_cal) calibrate(conf);
// Single-pass gaps have physical stride B even on a five-row replay.
// Merged chains and carried tails were already repacked to slots_n.
const int gap_stride = (b1_stride && !used_carry && slots_n < B) ? B : slots_n;
constexpr int W4_MAX_SLOTS=2*DSPARK_MAX_BLOCK;
int parent[W4_MAX_SLOTS]{},depth[W4_MAX_SLOTS]{},forks=0,main_row=0;
double reach=1.,gain[W4_MAX_SLOTS]{},expected=1.;
for(int i=0;i<slots_n;i++){
    parent[i]=-1;
    int next=-1,alt=-1;
    for(int j=main_row+1;j<M;j++)if(hs.parent[j]==main_row){
        if(hs.tokens[j]==dsp[i])next=j;
        if(hs.tokens[j]==top2_tok[i])alt=j;
    }
    if(top2_tok[i]!=dsp[i] && (next>=0 || alt>=0)) {
        parent[i]=main_row;
        const double raw=reach*conf.branch_value[i]/.75;
        gain[i]=raw;
        if(alt>=0){
            parent[i]=alt;depth[i]=1;++forks;
            if (alt < 64) fork_mask |= 1ull << alt;
            const double p_cal=raw*fork_gain_scale;
            expected+=p_cal;fork_pred_step+=p_cal;
        }
    }
    if(next<0)break;
    reach*=conf.primary_prob[i];expected+=reach;main_row=next;
}
while(M<cap){
    const double rate=expected/(use_cal ? cf_step_ms[M-1] :
                                 draft_width::base_ms+draft_width::extra_ms[M-1]);
    int best=-1;double best_p_cal=0,win_raw=0;
    for(int i=0;i<slots_n;i++){
        const int d=depth[i];
        if(parent[i]<0 || d>params.fork_depth || (d==0 && forks>=3) || i+d>=slots_n)continue;
        const int tok=chains[d][i];
        if(tok<0 || tok>=VOCAB_SIZE)continue;
        double raw=gain[i];
        if(d){
            const float g=gaps_all[(d-1)*gap_stride+i];
            raw*=1./(1.+std::exp(.9-.59*std::clamp(double(g),0.,10.)));
        }
        // Exact rate-improving condition on the calibrated probability:
        // (expected + p)/(base+extra+cost) > expected/(base+extra)
        // <=> p > expected*cost/(base+extra) == rate*cost.
        const double p_cal=raw*fork_gain_scale;
        static const double fork_cost_frac=[](){
            const char* v=std::getenv("DSV41_FORK_COST_FRAC");
            double f=(v && *v)?std::atof(v):0.35;
            return f>0.05 && f<=1.0 ? f : 0.35;
        }();
        static const double fork_cost_frac_t1=[](){
            const char* v=std::getenv("DSV41_FORK_COST_FRAC_T1");
            if(!v || !*v) return -1.0;
            double f=std::atof(v);
            return f>0.05 && f<=1.0 ? f : -1.0;
        }();
        const double active_fork_frac = (temperature > 0.f && fork_cost_frac_t1 > 0.0)
                                            ? fork_cost_frac_t1 : fork_cost_frac;
        const double raw_cost=use_cal ? cf_step_ms[M]-cf_step_ms[M-1] :
                                  draft_width::extra_ms[M]-draft_width::extra_ms[M-1];
        const double cost=raw_cost*(d==0 ? active_fork_frac : std::min(1.0, active_fork_frac + 0.30));
        if(p_cal>=fork_min_p_floor && p_cal>rate*cost && p_cal>best_p_cal){
            best=i;best_p_cal=p_cal;win_raw=raw;
        }
    }
    if(best<0)break;
    const int child=add_tree_child(parent[best],chains[depth[best]][best]);
    if(child<0)break;
    if(depth[best]++==0)++forks;
    parent[best]=child;gain[best]=win_raw;
    expected+=best_p_cal;fork_pred_step+=best_p_cal;
}
