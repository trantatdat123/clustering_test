# 1. DBSTREAM (Density-Based Stream Clustering with Shared Density Graph)

## Tổng quan pipeline

```mermaid
flowchart TD
    %% Hahsler & Bolanos (2016) - DBSTREAM full pipeline
    in_stream(["Data stream point x: [d]<br/>Tham so: r, lambda, t_gap, w_min, alpha [Alg.1]"])
    frnn["Tim fixed-radius nearest neighbors<br/>N = findFixedRadiusNN(x, MC, r)<br/>N: list of MC indices [Alg.1, Sec.3.1]"]
    update_mc["Cap nhat hoac tao moi Micro-Cluster<br/>MC: [(c:[d], w:[1], t:[1])] x k' [Alg.1]"]
    update_sd["Cap nhat Shared Density Graph S<br/>S: sparse adj list (s_ij:[1], t:[1]) [Alg.1, Sec.3.3]"]
    anti_collapse["Chong sap cum (Prevent Collapsing)<br/>Kiem tra dist(mc_i[c], mc_j[c]) < r [Alg.1, Sec.3.2]"]
    cleanup_chk{"t mod t_gap == 0?<br/>[Sec.3.4, Sec.3.5]"}
    cleanup_run["CLEANUP: Xoa weak MC & weak s_ij<br/>MC: k' <= 2*t_gap [Alg.2, Sec.5]"]
    recluster_req{"Co yeu cau Recluster?<br/>(Offline on-demand) [Sec.4]"}
    recluster_run["RECLUSTER: Xay dung C & tim<br/>connected components (C >= alpha)<br/>Output: Macro-clusters [k] [Alg.3]"]
    next_pt(["Tang t <- t + 1<br/>Cho diem tiep theo [Alg.1]"])

    in_stream --> frnn
    frnn --> update_mc
    update_mc --> update_sd
    update_sd --> anti_collapse
    anti_collapse --> cleanup_chk
    cleanup_chk -->|"Yes"| cleanup_run
    cleanup_chk -->|"No"| recluster_req
    cleanup_run --> recluster_req
    recluster_req -->|"Yes"| recluster_run
    recluster_req -->|"No"| next_pt
    recluster_run --> next_pt
```

## Luồng chi tiết bước 1: Online Update (UPDATE)

```mermaid
flowchart TD
    start_upd(["Input: x: [d], MC, S, t, r, lambda [Alg.1]"])
    find_nn["N <- findFixedRadiusNN(x, MC, r)<br/>(vi du: k-d tree) [Alg.1, Sec.3.1]"]
    chk_empty{"|N| < 1?<br/>[Alg.1]"}
    create_mc["Tao MC moi: (c = x, t = t, w = 1)<br/>Them vao MC [Alg.1]"]

    subgraph sg_update_loop ["Cap nhat MC va Shared Density [Alg.1 lines 6-14]"]
        loop_i{"Con i in N?<br/>[Alg.1]"}
        fade_w["mc_i[w] <- mc_i[w] * 2^(-lambda*(t - mc_i[t])) + 1<br/>[Alg.1, Sec.3.4]"]
        move_c["Luu vi tri cu; tinh h(x, mc_i[c]) = exp(-||x - mc_i[c]||^2 / (2*(r/3)^2))<br/>mc_i[c] <- mc_i[c] + h(x, mc_i[c]) * (x - mc_i[c]) [Sec.3.2, Alg.1]"]
        set_t_i["mc_i[t] <- t [Alg.1]"]
        loop_j{"Con j in N voi j > i?<br/>[Alg.1]"}
        upd_sij["s_ij <- s_ij * 2^(-lambda*(t - s_ij[t])) + 1<br/>s_ij[t] <- t [Alg.1]"]
    end

    subgraph sg_collapse ["Chong sap cum [Alg.1 lines 15-19]"]
        loop_pair{"Con cap (i, j) in N x N, j > i?<br/>[Alg.1]"}
        chk_dist{"dist(mc_i[c], mc_j[c]) < r?<br/>[Alg.1, Sec.3.2]"}
        revert_pos["Khoi phuc mc_i[c], mc_j[c] ve vi tri cu<br/>[Alg.1, Sec.3.2]"]
    end

    inc_t["t <- t + 1 [Alg.1]"]
    done_upd(["Ket thuc UPDATE(x) [Alg.1]"])

    start_upd --> find_nn
    find_nn --> chk_empty
    chk_empty -->|"Yes"| create_mc
    create_mc --> inc_t
    chk_empty -->|"No"| loop_i
    loop_i -->|"Yes"| fade_w
    fade_w --> move_c
    move_c --> set_t_i
    set_t_i --> loop_j
    loop_j -->|"Yes"| upd_sij
    upd_sij --> loop_j
    loop_j -->|"No"| loop_i
    loop_i -->|"No"| loop_pair
    loop_pair -->|"Yes"| chk_dist
    chk_dist -->|"Yes"| revert_pos
    revert_pos --> loop_pair
    chk_dist -->|"No"| loop_pair
    loop_pair -->|"No"| inc_t
    inc_t --> done_upd
```

## Luồng chi tiết bước 2: Periodic Cleanup (CLEANUP)

```mermaid
flowchart TD
    start_cln(["Input: lambda, alpha, t_gap, t, MC, S [Alg.2]"])
    calc_wweak["w_weak = 2^(-lambda * t_gap)<br/>[Sec.3.4, Alg.2]"]

    subgraph sg_clean_mc ["Loc weak Micro-Clusters [Alg.2 lines 3-7]"]
        loop_mc{"Con mc in MC?<br/>[Alg.2]"}
        chk_mc{"mc[w] * 2^(-lambda*(t - mc[t])) < w_weak?<br/>[Def.3.4, Alg.2]"}
        rem_mc["Xoa mc khoi MC [Alg.2]"]
    end

    subgraph sg_clean_s ["Loc weak Shared Density entries [Alg.2 lines 8-12]"]
        loop_s{"Con s_ij in S?<br/>[Alg.2]"}
        chk_s{"s_ij * 2^(-lambda*(t - s_ij[t])) < alpha * w_weak?<br/>[Def.3.5, Alg.2]"}
        rem_s["Xoa s_ij khoi S [Alg.2]"]
    end

    done_cln(["Ket thuc CLEANUP() [Alg.2]"])

    start_cln --> calc_wweak
    calc_wweak --> loop_mc
    loop_mc -->|"Yes"| chk_mc
    chk_mc -->|"Yes"| rem_mc
    rem_mc --> loop_mc
    chk_mc -->|"No"| loop_mc
    loop_mc -->|"No"| loop_s
    loop_s -->|"Yes"| chk_s
    chk_s -->|"Yes"| rem_s
    rem_s --> loop_s
    chk_s -->|"No"| loop_s
    loop_s -->|"No"| done_cln
```

## Luồng chi tiết bước 3: Offline Reclustering (RECLUSTER)

```mermaid
flowchart TD
    start_rec(["Input: lambda, alpha, w_min, t, MC, S [Alg.3]"])
    init_c["Khoi tao weighted adjacency list C <- empty<br/>[Def.4.1, Alg.3]"]

    subgraph sg_build_c ["Xay dung Connectivity Graph G_c [Alg.3 lines 3-7]"]
        loop_sij{"Con s_ij in S?<br/>[Alg.3]"}
        chk_strong{"MC_i[w] >= w_min AND MC_j[w] >= w_min?<br/>(Strong MCs) [Def.4.3, Def.4.4, Alg.3]"}
        calc_cij["c_ij <- s_ij / ((MC_i[w] + MC_j[w]) / 2)<br/>Them canh (i, j, c_ij) vao C [Def.4.1, Alg.3]"]
    end

    subgraph sg_cc ["Phan cum bang alpha-connectedness [Alg.3 line 8]"]
        filter_alpha["Loc cac canh co c_ij >= alpha<br/>(2D mac dinh alpha = 0.3) [Def.4.2, Sec.4.1]"]
        find_cc["findConnectedComponents(C >= alpha)<br/>[Alg.3, Sec.4.4]"]
    end

    done_rec(["Output: Tap Macro-clusters [k] [Alg.3]"])

    start_rec --> init_c
    init_c --> loop_sij
    loop_sij -->|"Yes"| chk_strong
    chk_strong -->|"Yes"| calc_cij
    calc_cij --> loop_sij
    chk_strong -->|"No"| loop_sij
    loop_sij -->|"No"| filter_alpha
    filter_alpha --> find_cc
    find_cc --> done_rec
```

## Luồng dữ liệu và shape

```mermaid
flowchart LR
    pt["New Point x<br/>Shape: [d] [Sec.3.1]"]
    nn["Neighbor Set N<br/>Shape: [|N|], |N| <= K_d [Sec.5]"]
    mc_set["Micro-Clusters MC<br/>k' tuples (c:[d], w:[1], t:[1])<br/>k' <= 2*t_gap [Sec.3.5, Sec.5]"]
    sd_graph["Shared Density S<br/>Sparse edges <= k'*min(k'-1, K_d)<br/>(s_ij:[1], t:[1]) [Sec.5]"]
    conn_graph["Connectivity Graph C<br/>Strong MCs only, edges c_ij:[1]<br/>[Def.4.1, Alg.3]"]
    macro["Macro-Clusters<br/>k connected components (k << k')<br/>[Sec.2, Alg.3]"]

    pt -->|"findFixedRadiusNN(r)"| nn
    nn -->|"Competitive Learning & Fading"| mc_set
    nn -->|"Pairwise (i < j) Shared Weight"| sd_graph
    mc_set -->|"Filter w >= w_min"| conn_graph
    sd_graph -->|"c_ij = s_ij / avg(w_i, w_j)"| conn_graph
    conn_graph -->|"Threshold c_ij >= alpha + CC"| macro
```

## Tương tác giữa các thành phần

```mermaid
sequenceDiagram
    participant Stream as Data Stream
    participant Online as Online Component (UPDATE)
    participant Index as Spatial Index (k-d tree)
    participant Mem as Memory (MC, S)
    participant Cleaner as Cleanup Module
    participant Offline as Offline Component (RECLUSTER)

    loop Moi buoc thoi gian t [Alg.1]
        Stream->>Online: Gui diem du lieu x: [d]
        Online->>Index: findFixedRadiusNN(x, MC, r) [Sec.3.1]
        Index-->>Online: Tra ve tap lang gieng N
        alt |N| < 1 [Alg.1]
            Online->>Mem: Them MC moi (c=x, w=1, t=t)
        else |N| >= 1 [Alg.1]
            Online->>Mem: Fade & cap nhat w, c, t cho moi i in N
            Online->>Mem: Fade & tang s_ij cho moi cap (i < j) in N
            Online->>Mem: Revert mc_i[c], mc_j[c] neu dist < r [Sec.3.2]
        end
        opt Moi t_gap buoc [Sec.3.4, Alg.2]
            Online->>Cleaner: Goi CLEANUP()
            Cleaner->>Mem: Xoa weak MC (< w_weak) & weak s_ij (< alpha*w_weak)
        end
    end
    opt Khi nguoi dung yeu cau phan cum [Sec.4, Alg.3]
        Offline->>Mem: Doc MC va S
        Offline->>Offline: Xay dung C cho strong MCs & tim CC(C >= alpha)
    end
```

## Máy trạng thái của Micro-Cluster

```mermaid
stateDiagram-v2
    [*] --> Created : |N| < 1, w=1 [Alg.1]
    Created --> Noisy : w < w_min [Def.4.3]
    Noisy --> Strong : Nhan them diem, w >= w_min [Def.4.4]
    Strong --> Strong : Nhan diem trong ban kinh r, fade & move [Alg.1]
    Noisy --> Weak : Khong nhan diem, w_faded < w_weak [Def.3.4]
    Strong --> Noisy : Concept drift, w_faded < w_min [Sec.3.4, Def.4.3]
    Strong --> Weak : Khong nhan diem trong log2(w)/lambda + t_gap buoc [Sec.3.4]
    Weak --> Removed : CLEANUP() moi t_gap buoc [Alg.2]
    Removed --> [*]
```

## Xử lý biên và lỗi

```mermaid
flowchart TD
    edge_in(["Cac tinh huong bien trong DBSTREAM"])
    c1{"Khong co MC nao<br/>trong ban kinh r? [Alg.1]"}
    a1["Tao MC moi (c=x, w=1, t=t)<br/>[Alg.1]"]
    c2{"Hai MC di chuyen lai gan<br/>dist(mc_i[c], mc_j[c]) < r? [Sec.3.2]"}
    a2["Revert ca hai tam ve vi tri cu<br/>de ngan collapsing MCs [Alg.1]"]
    c3{"MC nhieu hoac loi thoi<br/>do concept drift? [Sec.3.4]"}
    a3["Lazy fading theo 2^(-lambda*dt);<br/>CLEANUP xoa neu < w_weak;<br/>RECLUSTER loai w < w_min [Alg.2, Alg.3]"]
    c4{"Bo nho day hoac toc do cham?<br/>[Sec.3.4]"}
    a4["Giam dong t_gap de xoa weak entries<br/>thuong xuyen hon [Sec.3.4]"]
    c5{"Du lieu chieu cao (d lon)?<br/>[Sec.4.3, Sec.5]"}
    a5["The tich giao giam manh (Table 1);<br/>gioi han bac boi min(k'-1, K_d);<br/>can subspace clustering (huong mo rong) [Sec.4.3]"]
    edge_done(["Tiep tuc luong xu ly"])

    edge_in --> c1
    c1 -->|"Yes"| a1 --> edge_done
    c1 -->|"No"| c2
    c2 -->|"Yes"| a2 --> edge_done
    c2 -->|"No"| c3
    c3 -->|"Yes"| a3 --> edge_done
    c3 -->|"No"| c4
    c4 -->|"Yes"| a4 --> edge_done
    c4 -->|"No"| c5
    c5 -->|"Yes"| a5 --> edge_done
    c5 -->|"No"| edge_done
```

# 2. Gaussian LDA (Collapsed Gibbs Sampling with Cholesky & Alias Tricks)

## Tổng quan pipeline

```mermaid
flowchart TD
    %% Das, Zaheer & Dyer (2015) - Gaussian LDA
    in_corp(["Corpus D voi word embeddings V_d: [N_d, M]<br/>Hyperparams: K, alpha, zeta=(mu, kappa, Psi, nu) [Sec.3, Sec.4]"])
    init_assign["Khoi tao ngau nhien z_{d,i} in {1..K}<br/>Tinh N_k, n_{k,d}, mu_k:[M], L_k:[M,M] [Sec.4.1, Sec.4.2]"]
    build_alias["Xay dung Alias Tables (tren background cores)<br/>cho stale language model term [Sec.4.2]"]
    remove_word["Loai bo v_{d,i} khoi topic cu z_old:<br/>Rank-1 Cholesky downdate L_{z_old} [Sec.4.1]"]
    sample_topic["Lay mau z_new bang Alias + Metropolis-Hastings<br/>ket hop sparse doc term n_{k,d} [Eq.1, Sec.4.2]"]
    add_word["Gan v_{d,i} vao topic moi z_new:<br/>Rank-1 Cholesky update L_{z_new} [Eq.4, Sec.4.1]"]
    conv_chk{"Dat so vong lap Gibbs<br/>hoac hoi tu? [INFERRED]"}
    out_model(["Output: Topic assignments z_{d,i}<br/>va posterior topic params (mu_k, Sigma_k) [Sec.4]"])

    in_corp --> init_assign
    init_assign --> build_alias
    build_alias --> remove_word
    remove_word --> sample_topic
    sample_topic --> add_word
    add_word --> conv_chk
    conv_chk -->|"No (Tiep tuc sweep)"| build_alias
    conv_chk -->|"Yes"| out_model
```

## Luồng chi tiết bước 1: Cholesky Rank-1 Update và Tính mật độ Multivariate-t

```mermaid
flowchart TD
    in_chol(["Input: vector v_{d,i}: [M], topic k params<br/>(N_k, kappa_k, nu_k, mu_k, L_k) [Sec.4.1]"])

    subgraph sg_rank1 ["Cap nhat nhanh Cholesky O(M^2) [Eq.2, Eq.4, Sec.4.1]"]
        op_type{"Them hay bo v_{d,i}<br/>khoi topic k? [Sec.4.1]"}
        upd_stats_add["Tang N_k, kappa_k, nu_k; cap nhat mu_k [Eq.2]<br/>Psi_k <- Psi_k + (kappa_k/(kappa_k - 1))*(mu_k - v_{d,i})(mu_k - v_{d,i})^T [Eq.4]"]
        chol_up["Cholesky Rank-1 Update tren L_k trong O(M^2) [Sec.4.1]"]
        upd_stats_rem["Giam N_k, kappa_k, nu_k; cap nhat mu_k [Sec.4.1]<br/>Rank-1 downdate tren Psi_k [Sec.4.1 fn.2]"]
        chol_down["Cholesky Rank-1 Downdate tren L_k trong O(M^2) [Sec.4.1]"]
    end

    subgraph sg_tdens ["Tinh log-density multivariate t [Eq.1, Sec.4.1]"]
        calc_det["Tinh log-determinant trong O(M):<br/>log(|Sigma_k|) = 2 * sum_{j=1..M} log(L_{j,j}) [Sec.4.1]"]
        calc_b["b = v_{d,i} - mu_k : [M] [Sec.4.1]"]
        fwd_sub["Giai he tam giac duoi L * x = b<br/>bang forward substitution trong O(M^2) [Sec.4.1]"]
        quad_form["Tinh (v_{d,i} - mu_k)^T * Sigma_k^(-1) * (v_{d,i} - mu_k)<br/>= x^T * x [Sec.4.1]"]
        eval_t["Tinh t_{nu_k - M + 1}(v_{d,i} | mu_k, ((kappa_k+1)/kappa_k)*Sigma_k)<br/>[Eq.1]"]
    end

    out_chol(["Output: Posterior predictive density & updated L_k [Sec.4.1]"])

    in_chol --> op_type
    op_type -->|"Add"| upd_stats_add --> chol_up --> calc_det
    op_type -->|"Remove"| upd_stats_rem --> chol_down --> calc_det
    op_type -->|"Eval only"| calc_det
    calc_det --> calc_b --> fwd_sub --> quad_form --> eval_t --> out_chol
```

## Luồng chi tiết bước 2: Alias Sampling + Metropolis-Hastings

```mermaid
flowchart TD
    in_amh(["Input: v_{d,i}: [M], sparse n_{k,d} (K_d active topics),<br/>stale Alias Table q_lm [Sec.4.2]"])

    subgraph sg_doc_term ["Tinh chinh xac Document Contribution [Sec.4.2]"]
        calc_doc["Voi moi k co n_{k,d} > 0 (K_d topics):<br/>p_doc(k) = n_{k,d} * t_{nu_k-M+1}(v_{d,i}|...)<br/>Chi phi O(K_d * M^2) [Eq.1, Sec.4.2]"]
        sum_doc["Tinh tong mass P_doc = sum_k p_doc(k) [INFERRED]"]
    end

    subgraph sg_mh ["Vong lap Metropolis-Hastings (vai buoc) [Sec.4.2]"]
        mh_loop{"Con buoc MH?<br/>[Sec.4.2]"}
        choose_mix{"Chon doc term voi xs<br/>P_doc / (P_doc + Q_lm)? [INFERRED]"}
        prop_doc["De xuat topic k* tu p_doc [Sec.4.2]"]
        prop_alias["De xuat topic k* tu stale Alias Table<br/>trong O(1) amortized (Vose) [Sec.4.2]"]
        calc_ratio["Tinh ti le chap nhan MH pi(k*, k_curr)<br/>dung posterior predictive hien tai [Sec.4.2]"]
        accept_chk{"Chap nhan k*?<br/>[Sec.4.2]"}
        set_curr["k_curr <- k* [Sec.4.2]"]
    end

    out_amh(["Output: Topic moi z_{d,i} = k_curr [Sec.4.2]"])

    in_amh --> calc_doc --> sum_doc --> mh_loop
    mh_loop -->|"Yes"| choose_mix
    choose_mix -->|"Doc term"| prop_doc --> calc_ratio
    choose_mix -->|"Stale LM term"| prop_alias --> calc_ratio
    calc_ratio --> accept_chk
    accept_chk -->|"Yes"| set_curr --> mh_loop
    accept_chk -->|"No"| mh_loop
    mh_loop -->|"No"| out_amh
```

## Luồng dữ liệu và shape

```mermaid
flowchart LR
    raw_doc["Document d<br/>N_d tokens [Sec.3]"]
    emb["Word Embeddings V_d<br/>Shape: [N_d, M] [Sec.3]"]
    stats["Topic Sufficient Stats<br/>mu_k: [K, M], L_k: [K, M, M]<br/>N_k: [K], n_{k,d}: [D, K] sparse [Sec.4]"]
    t_val["Posterior Predictive t-density<br/>Shape: [K_d] exact + O(1) stale [Sec.4.2]"]
    z_out["Topic Assignments z<br/>Shape: [D, N_d] [Sec.4]"]
    doc_feat["Document Topic Vector h<br/>Shape: [D, K] [Sec.5.2]"]

    raw_doc -->|"word2vec skip-gram"| emb
    emb -->|"Cholesky Rank-1 Update/Downdate"| stats
    stats -->|"Forward Sub Lx=b & Log-Det"| t_val
    t_val -->|"Alias + MH Sampling"| z_out
    z_out -->|"Aggregate counts n_{k,d}"| doc_feat
```

## Tương tác giữa các thành phần

```mermaid
sequenceDiagram
    participant Sampler as Collapsed Gibbs Sampler
    participant Chol as Cholesky Engine
    participant AliasW as Background Cores (Alias Builder)
    participant MH as Metropolis-Hastings Step

    AliasW->>AliasW: Xay dung stale Alias Tables cho LM term [Sec.4.2]
    loop Moi word embedding v_{d,i} [Sec.4]
        Sampler->>Chol: Downdate topic cu z_old voi v_{d,i} [Sec.4.1]
        Chol-->>Sampler: Cap nhat L_{z_old}, mu_{z_old}, N_{z_old}
        Sampler->>Chol: Tinh chinh xac p_doc cho K_d active topics [Sec.4.2]
        Chol-->>Sampler: Tra ve p_doc
        loop Vai buoc MH [Sec.4.2]
            MH->>AliasW: Lay mau proposal k* trong O(1) (neu chon LM term)
            AliasW-->>MH: Tra ve k*
            MH->>Chol: Tinh true density tai k* va k_curr
            Chol-->>MH: Tra ve density de tinh MH ratio
        end
        MH-->>Sampler: Tra ve topic moi z_new
        Sampler->>Chol: Rank-1 Update topic moi z_new voi v_{d,i} [Eq.4]
    end
```

## Vòng lặp huấn luyện và suy luận (Collapsed Gibbs Sweeps)

```mermaid
flowchart TD
    tr_start(["Bat dau huan luyen / suy luan Gaussian LDA [Sec.4, Sec.5.2]"])
    tr_init["Khoi tao prior: Psi = 3*I [Sec.4.1 fn.3]<br/>Gan ngau nhien z_{d,i} in {1..K} [Sec.4.2]<br/>Tinh Cholesky ban dau L_k = chol(Sigma_k)"]
    sweep_loop{"iter < max_iters?<br/>[UNSPECIFIED]"}
    doc_loop{"Con document d in D?<br/>[Sec.4]"}
    word_loop{"Con word i = 1..N_d?<br/>[Sec.4]"}
    step_sample["Downdate z_{d,i} -> Sample z_new (Alias+MH)<br/>-> Update z_new (Cholesky) [Sec.4.1, Sec.4.2]"]
    mode_chk{"Che do Test held-out?<br/>[Sec.5.2]"}
    fix_mode["G-LDA (fix): Giu co dinh (mu_k, Sigma_k)<br/>chi resample z tren test set [Sec.5.2]"]
    online_mode["G-LDA (batch): Dua test theo mini-batch<br/>va cap nhat ca topic params [Sec.5.2]"]
    eval_ll["Theo doi average log-likelihood [Fig.2]"]
    tr_done(["Hoan thanh: Tra ve final sample z va (mu_k, Sigma_k) [Sec.5.1]"])

    tr_start --> tr_init --> sweep_loop
    sweep_loop -->|"Yes"| doc_loop
    doc_loop -->|"Yes"| word_loop
    word_loop -->|"Yes"| step_sample --> word_loop
    word_loop -->|"No"| doc_loop
    doc_loop -->|"No"| eval_ll --> sweep_loop
    sweep_loop -->|"No"| mode_chk
    mode_chk -->|"Train only"| tr_done
    mode_chk -->|"Test fix"| fix_mode --> tr_done
    mode_chk -->|"Test online batch"| online_mode --> tr_done
```

## Xử lý biên và lỗi

```mermaid
flowchart TD
    g_edge_in(["Cac tinh huong bien trong Gaussian LDA"])
    gc1{"Tu moi (OOV) trong<br/>tai lieu held-out? [Sec.1, Sec.5.2]"}
    ga1["Dung pre-trained word2vec embedding v(w);<br/>tinh density theo Gaussian topic [Sec.5.2]"]
    gc2{"Ma tran hiep phuong sai Sigma_k<br/>can xac dinh duong? [Sec.4.1]"}
    ga2["Dat prior covariance Psi = 3*I<br/>dam bao positive definite [Sec.4.1 fn.3]"]
    gc3{"Vong lap dau n_{k,d} chua thưa<br/>do khoi tao ngau nhien? [Sec.4.2]"}
    ga3["Alias+Cholesky tu tang toc sau vai vong lap<br/>khi n_{k,d} tro nen thưa (K_d << K) [Sec.4.2]"]
    gc4{"Tu da nghia (polysemous words)?<br/>[Sec.6]"}
    ga4["Chua xu ly (han che cua single-prototype;<br/>de xuat multi-prototype o Future Work) [Sec.6]"]
    g_edge_done(["Ket thuc kiem tra bien"])

    g_edge_in --> gc1
    gc1 -->|"Yes"| ga1 --> g_edge_done
    gc1 -->|"No"| gc2
    gc2 -->|"Yes"| ga2 --> g_edge_done
    gc2 -->|"No"| gc3
    gc3 -->|"Yes"| ga3 --> g_edge_done
    gc3 -->|"No"| gc4
    gc4 -->|"Yes"| ga4 --> g_edge_done
    gc4 -->|"No"| g_edge_done
```

# 3. IGMMFTWD (Incremental GMM Based on Fuzzy Three-Way Decision)

## Tổng quan pipeline

```mermaid
flowchart TD
    %% Shen et al. (2026) - IGMMFTWD
    in_data(["Training set U: [|U|, a]<br/>Stream S = {x_1..x_m}: [m, a]<br/>Params: b_max=300, alpha=0.75, beta=0.4, z=1.1 [Alg.1, Alg.2]"])
    kdn_clean["Loc nhieu tren U bang KDN(x) (K=5, threshold 0.8)<br/>[Eq.20, Sec.3.4]"]
    init_gmm["Khoi tao GMM G_t = {g_1..g_N} (max 3/class)<br/>bang EM + chon theo AIC [Eq.3, Sec.2.3, Alg.2]"]
    pred_xt["Du doan nhan y_hat(x_t) = max_i Pr(g_i | x_t)<br/>y_hat: scalar [Eq.4, Eq.5, Alg.2]"]
    ftwd_call["FTWD(B_t, g_i): Tinh FNN & Entropy<br/>Chia {P_t, N_t, B_t_reg} [Alg.1]"]
    rejudge["Tai danh gia vung bien B_t_reg bang lambda_t(x_h)<br/>Chuyen vao P_t hoac N_t [Eq.16, Alg.2]"]
    buf_upd["Cap nhat Buffer B_t <- B_t U {x_t}<br/>Xoa mau cu nhat neu |B_t| > b_max [Alg.2]"]
    drift_chk{"Phat hien drift?<br/>(Co x_h in P_t voi y_hat(x_h) == y(x_h)) [Alg.2]"}
    local_retrain["Xoa cac mau concept cu khoi B_t<br/>Retrain cuc bo sub-clusters g_t tren B_t [Sec.3.3, Alg.2]"]
    param_upd["Cap nhat tang dan tham so GMM<br/>theta_i, mu_i(t), D_i(t) [Eq.17-19, Alg.2]"]
    out_pred(["Tra ve {y_hat(x_1)..y_hat(x_m)} [Alg.2]"])

    in_data --> kdn_clean --> init_gmm --> pred_xt
    pred_xt --> ftwd_call --> rejudge --> buf_upd --> drift_chk
    drift_chk -->|"Yes (drift == 1)"| local_retrain --> out_pred
    drift_chk -->|"No (drift == 0)"| param_upd --> out_pred
```

## Luồng chi tiết bước 1: Fuzzy Three-Way Decision (FTWD)

```mermaid
flowchart TD
    in_ftwd(["Input: Buffer B_t: [|B_t|, a], g_i,<br/>alpha=0.75, beta=0.4, z=1.1 [Alg.1]"])
    init_reg["Khoi tao P_t={}, N_t={}, B_reg={} [Alg.1]"]

    subgraph sg_rdist ["Tinh 4 khoang cach vung theo lop [Def.1, Eq.6, Alg.1]"]
        calc_f["Voi moi x_h in B_t, n = 1,2,3,4:<br/>f(x_h, R_n(x_h)) = (1/|R_n|) * sum ||x_h - x_k|| [Eq.6]"]
    end

    subgraph sg_fnn ["Xay dung Fuzzy Nearest Neighbours [Def.2, Def.3, Eq.11-13]"]
        loop_h1{"Con x_{h1} in B_t?<br/>[Alg.1]"}
        calc_c["Voi moi x_{h2} in B_t: tinh drift distance C(x_{h1}, x_{h2})<br/>theo nhanh y_{h1} == y_{h2} hay != [Def.2]"]
        calc_w["Tinh sigma_t [Eq.12] va trong so:<br/>w_t(x_{h1}, x_{h2}) = exp(-(C + d^2) / sigma_t^2) [Eq.11]"]
        calc_stat["Tinh mean eta_t va std epsilon cua w_t [Sec.3.1, Alg.1]"]
        sel_fnn["Chon FNN: delta_t(x_{h1}) = {x_{h2} : w_t >= eta_t + z*epsilon}<br/>[Eq.13, Alg.1]"]
    end

    subgraph sg_ent ["Tinh Entropy & Phan chia 3 vung [Eq.14, Eq.15, Alg.1]"]
        calc_h["H(x_{h1}) = - sum_{y_j} (W(x_{h1}, y_j)/W(x_{h1})) * log(...)<br/>[Eq.15]"]
        chk_alpha{"H(x_{h1}) >= alpha?<br/>[Eq.14, Alg.1]"}
        add_pos["P_t <- P_t U {x_{h1}} [Alg.1]"]
        chk_beta{"H(x_{h1}) <= beta?<br/>[Eq.14, Alg.1]"}
        add_neg["N_t <- N_t U {x_{h1}} [Alg.1]"]
        add_bnd["B_reg <- B_reg U {x_{h1}} [Alg.1]"]
    end

    out_ftwd(["Return {P_t, N_t, B_reg} [Alg.1]"])

    in_ftwd --> init_reg --> calc_f --> loop_h1
    loop_h1 -->|"Yes"| calc_c --> calc_w --> calc_stat --> sel_fnn --> calc_h --> chk_alpha
    chk_alpha -->|"Yes"| add_pos --> loop_h1
    chk_alpha -->|"No"| chk_beta
    chk_beta -->|"Yes"| add_neg --> loop_h1
    chk_beta -->|"No"| add_bnd --> loop_h1
    loop_h1 -->|"No"| out_ftwd
```

## Luồng chi tiết bước 2: Tái đánh giá vùng biên và Thích nghi cục bộ

```mermaid
flowchart TD
    in_adp(["Input: {P_t, N_t, B_reg}, x_t, B_t, G_t [Alg.2]"])

    subgraph sg_bnd ["Tai danh gia Boundary Region [Eq.16, Alg.2 lines 5-12]"]
        loop_b{"Con x_h in B_reg?<br/>[Alg.2]"}
        cond_err{"(y_hat != y_h AND Q_h > |delta_t|/2)<br/>OR (y_hat == y_h AND Q_h < |delta_t|/2)? [Eq.16]"}
        atten_lam["lambda_t(x_h) <- lambda_t(x_h) - rho * exp(-Pr(g_i|x_h))<br/>[Eq.16]"]
        reset_lam["lambda_t(x_h) <- 1 [Eq.16]"]
        chk_lam{"lambda_t(x_h) >= 0?<br/>[Alg.2]"}
        to_neg["N_t <- N_t U {x_h} [Alg.2]"]
        to_pos["P_t <- P_t U {x_h} [Alg.2]"]
    end

    subgraph sg_filt ["Loc concept cu & Cap nhat GMM [Alg.2 lines 13-25]"]
        upd_buf["B_t <- B_t U {x_t}; neu |B_t| > b_max xoa mau cu nhat [Alg.2]"]
        init_dr["drift <- 0 [Alg.2]"]
        loop_p{"Con x_h in P_t voi<br/>y_hat(x_h) == y(x_h)? [Alg.2]"}
        del_old["Xoa x_h khoi B_t; drift <- 1 [Alg.2]"]
        chk_dr{"drift == 1?<br/>[Alg.2]"}
        retrain_g["Retrain cuc bo sub-clusters g_t tren B_t<br/>(g_i cua x_t va cac nhan con lai trong P_t) [Sec.3.3, Alg.2]"]
        inc_g["Cap nhat tang dan theta_i [Eq.17],<br/>mu_i(t) [Eq.18], D_i(t) [Eq.19] [Alg.2]"]
    end

    out_adp(["Ket thuc buoc t [Alg.2]"])

    in_adp --> loop_b
    loop_b -->|"Yes"| cond_err
    cond_err -->|"Yes"| atten_lam --> chk_lam
    cond_err -->|"No"| reset_lam --> chk_lam
    chk_lam -->|"Yes"| to_neg --> loop_b
    chk_lam -->|"No"| to_pos --> loop_b
    loop_b -->|"No"| upd_buf --> init_dr --> loop_p
    loop_p -->|"Yes"| del_old --> loop_p
    loop_p -->|"No"| chk_dr
    chk_dr -->|"Yes"| retrain_g --> out_adp
    chk_dr -->|"No"| inc_g --> out_adp
```

## Luồng dữ liệu và shape

```mermaid
flowchart LR
    u_set["Training Set U<br/>Shape: [|U|, a] [Sec.2.3]"]
    gmm_p["GMM G_t = {g_1..g_N}<br/>mu_i:[N,a], D_i:[N,a,a], theta_i:[N]<br/>[Sec.2.3, Sec.3.3]"]
    buf["Sliding Buffer B_t<br/>Shape: [|B_t|, a], |B_t| <= 300 [Alg.2]"]
    w_mat["Importance Weights w_t<br/>Shape: [|B_t|, |B_t|] [Eq.11]"]
    ent_vec["Entropy H(x_h) & Regions<br/>H:[|B_t|] -> {P_t, B_reg, N_t} [Eq.14, Eq.15]"]
    out_y["Predictions y_hat<br/>Shape: [m] [Alg.2]"]

    u_set -->|"KDN Filter + EM + AIC"| gmm_p
    buf -->|"4 Region Distances + Eq.11"| w_mat
    w_mat -->|"Threshold eta_t + z*eps & Eq.15"| ent_vec
    ent_vec -->|"Eq.16 + Delete old concepts"| buf
    buf -->|"Local Retrain or Eq.17-19"| gmm_p
    gmm_p -->|"argmax Pr(g_i|x_t)"| out_y
```

## Tương tác giữa các thành phần

```mermaid
sequenceDiagram
    participant Stream as Data Stream S
    participant GMM as GMM Model G_t
    participant FTWD as FTWD Module (Alg.1)
    participant Buf as Buffer B_t

    loop Moi mau x_t in S [Alg.2]
        Stream->>GMM: Gui x_t: [a]
        GMM-->>Stream: Du doan y_hat(x_t) [Eq.4, Eq.5]
        GMM->>FTWD: Goi FTWD(B_t, g_i) [Alg.1]
        FTWD->>Buf: Doc cac mau lich su trong B_t
        FTWD-->>GMM: Tra ve {P_t, N_t, B_reg}
        GMM->>GMM: Tai danh gia B_reg bang lambda_t(x_h) [Eq.16]
        GMM->>Buf: Them x_t, xoa mau cu nhat neu |B_t| > b_max
        alt Co mau x_h in P_t voi y_hat(x_h) == y(x_h) [Alg.2]
            GMM->>Buf: Xoa cac mau concept cu x_h khoi B_t
            Buf-->>GMM: Tra ve B_t da loc
            GMM->>GMM: Retrain cuc bo sub-clusters bi anh huong [Sec.3.3]
        else Khong co drift [Alg.2]
            GMM->>GMM: Cap nhat tang dan theta_i, mu_i, D_i [Eq.17-19]
        end
    end
```

## Máy trạng thái của mẫu lịch sử trong Buffer

```mermaid
stateDiagram-v2
    [*] --> InBuffer : x_t vao B_t [Alg.2]
    InBuffer --> Positive : H(x_h) >= alpha [Eq.14]
    InBuffer --> Boundary : beta < H(x_h) < alpha [Eq.14]
    InBuffer --> Negative : H(x_h) <= beta [Eq.14]
    Boundary --> Positive : lambda_t(x_h) < 0 [Alg.2]
    Boundary --> Negative : lambda_t(x_h) >= 0 [Alg.2]
    Positive --> DeletedDrift : y_hat(x_h) == y(x_h) (old concept) [Alg.2]
    Positive --> RetainedForRetrain : y_hat(x_h) != y(x_h) (new concept) [Sec.3.3]
    RetainedForRetrain --> InBuffer : Dung de retrain g_t [Sec.3.3]
    Negative --> InBuffer : Giu lai trong B_t
    InBuffer --> EvictedFIFO : |B_t| > b_max va la mau cu nhat [Alg.2]
    DeletedDrift --> [*]
    EvictedFIFO --> [*]
```

## Vòng lặp huấn luyện (Khởi tạo GMM bằng EM và AIC)

```mermaid
flowchart TD
    em_start(["Input: Training set U [Sec.2.3, Sec.3.4]"])
    em_kdn["Loc nhieu bang KDN(x) voi K=5 [Eq.20]"]
    class_loop{"Con class c in Y?<br/>[Sec.2.3]"}
    k_loop{"n = 1..3 Gaussians?<br/>[Sec.2.3]"}
    em_init["Khoi tao mu_i, D_i, theta_i [Sec.2.3]"]
    em_step["E-step: tinh Pr(g_i|x_h) [Eq.5]<br/>M-step: cap nhat mu_i, D_i, theta_i<br/>Toi da hoa L [Eq.3]"]
    em_conv{"EM hoi tu hoac<br/>dat I vong lap? [Sec.3.5]"}
    calc_aic["Tinh chi so AIC cho mo hinh n Gaussians [Sec.2.3]"]
    sel_best["Chon GMM tot nhat cho class c theo AIC [Sec.2.3]"]
    em_done(["Output: Initial GMM G_t = {g_1..g_N} [Alg.2]"])

    em_start --> em_kdn --> class_loop
    class_loop -->|"Yes"| k_loop
    k_loop -->|"Yes"| em_init --> em_step --> em_conv
    em_conv -->|"No"| em_step
    em_conv -->|"Yes"| calc_aic --> k_loop
    k_loop -->|"No"| sel_best --> class_loop
    class_loop -->|"No"| em_done
```

## Xử lý biên và lỗi

```mermaid
flowchart TD
    i_edge_in(["Cac tinh huong bien trong IGMMFTWD"])
    ic1{"Nhieu trong tap huan luyen<br/>khoi tao U? [Sec.3.4]"}
    ia1["Loai bo mau co KDN(x) > 0.8 (K=5);<br/>khong loc nhieu khi du doan stream [Eq.20, Sec.3.4]"]
    ic2{"Buffer B_t vuot qua b_max?<br/>[Alg.2]"}
    ia2["Xoa mau ton tai lau nhat (FIFO)<br/>khoi B_t [Alg.2 line 15]"]
    ic3{"Mo rong concept lanh manh<br/>hoac mat can bang lop? [Sec.3.2]"}
    ia3["Dua vao Boundary B_reg; dung Q_h va<br/>lambda_t(x_h) de giam bao dong gia [Eq.16]"]
    ic4{"So luong cum k tang qua lon<br/>do bao dong drift gia? [Sec.4.4]"}
    ia4["Hieu nang giam (ghi nhan trong thuc nghiem;<br/>chua co co che gop cum tu dong) [Sec.4.4]"]
    i_edge_done(["Tiep tuc xu ly"])

    i_edge_in --> ic1
    ic1 -->|"Yes"| ia1 --> i_edge_done
    ic1 -->|"No"| ic2
    ic2 -->|"Yes"| ia2 --> i_edge_done
    ic2 -->|"No"| ic3
    ic3 -->|"Yes"| ia3 --> i_edge_done
    ic3 -->|"No"| ic4
    ic4 -->|"Yes"| ia4 --> i_edge_done
    ic4 -->|"No"| i_edge_done
```

# 4. SDE (Sentiment Distribution Enhanced DPMM)

## Tổng quan pipeline

```mermaid
flowchart TD
    %% Liu, Chen & He (2022) - SDE Algorithm
    in_sde(["Short text stream D = {d_1, d_2, ...}<br/>Priors: alpha, beta, Psi_0=(m_0, lambda_0, v_0, eps_0^2) [Alg.1, Eq.7]"])
    preproc["Tien xu ly & tach tu W^(i): [|d_i|]<br/>Phan tich cam xuc VADER -> s_i: [1] [Fig.2, Sec.5.1.1]"]
    calc_sent["Tinh xs du doan hau nghiem cam xuc (Student-t)<br/>p(s_i | d_{-i}, c, Phi) cho moi cum [Eq.11, Alg.1]"]
    calc_word["Tinh xs du doan hau nghiem tu (Dirichlet-Mult)<br/>p(W^(i) | d_{-i}, c, Phi) cho moi cum [Eq.13, Alg.1]"]
    calc_joint["Ket hop phan phoi dong thoi (doc lap dieu kien)<br/>p(d_i | d_{-i}, c, Phi) = p(W^(i)|...) * p(s_i|...) [Eq.10, Alg.1]"]
    calc_crp["Nhan voi tien nghiem CRP:<br/>p_k (cum cu) va p_{K+1} (cum moi) [Eq.9, Alg.1]"]
    assign_c["Gan cum co xs lon nhat: c_i = argmax(p_k)<br/>[Alg.1]"]
    upd_post["Cap nhat tham so hau nghiem NiChi^2 Psi_{c_i}<br/>va tan suat tu cua cum z_{c_i} [Eq.12, Alg.1]"]
    out_sde(["Output: Cluster ID c_i; lap lai cho d_{i+1} [Alg.1]"])

    in_sde --> preproc --> calc_sent --> calc_word --> calc_joint --> calc_crp --> assign_c --> upd_post --> out_sde
```

## Luồng chi tiết bước 1: Tính phân phối dự đoán hậu nghiệm và Gán cụm (One-Pass)

```mermaid
flowchart TD
    %% Note: Eq.12 in paper writes sum(s_i - s_bar) without explicit ^2; kept faithful with note
    sde_in(["Input: d_i = (W^(i), s_i), tap cum hien tai {z_1..z_K} [Alg.1]"])

    subgraph sg_existing ["Tinh xac suat cho tung cum hien co k = 1..K [Alg.1]"]
        loop_k{"Con cum k <= K?<br/>[Alg.1]"}
        p_sent_k["p_s(k) = t_{v_n}(s_i | m_n, (1 + lambda_n)*eps_n^2 / lambda_n)<br/>[Eq.11]"]
        p_word_k["p_w(k) = prod_{w in d_i} prod_{j=1..f_{d_i}^(w)} (f_{z_k}^(w) + beta + j - 1)<br/>/ prod_{l=1..|d_i|} (|v|_{z_k} + |V|*beta + l - 1) [Eq.13]"]
        p_k_calc["p_k = (|z_{k,-i}| / (|d| + alpha*|d| - 1)) * p_w(k) * p_s(k)<br/>[Eq.9, Eq.10, Alg.1]"]
    end

    subgraph sg_new ["Tinh xac suat tao cum moi K+1 [Eq.9, Alg.1]"]
        p_new_calc["Dung prior Psi_0 va f_{z}=0 tinh p_s(K+1), p_w(K+1)<br/>p_{K+1} = (alpha*|d| / (|d| + alpha*|d| - 1)) * p_w(K+1) * p_s(K+1)<br/>[Eq.9, Eq.10, Alg.1]"]
    end

    subgraph sg_assign ["Gan cum & Cap nhat hau nghiem [Eq.12, Alg.1]"]
        do_argmax["c_i = argmax_{k in 1..K+1} p_k [Alg.1]"]
        chk_new{"c_i == K + 1?<br/>[INFERRED]"}
        init_ck["Khoi tao cum moi z_{K+1}; K <- K + 1 [INFERRED]"]
        upd_ni["Cap nhat NiChi^2 cua z_{c_i} voi n mau:<br/>lambda_n = lambda_0 + n; m_n = (lambda_0*m_0 + n*s_bar)/lambda_n;<br/>v_n = v_0 + n; v_n*eps_n^2 = v_0*eps_0^2 + sum(s_j - s_bar)^2 + (n*lambda_0/(lambda_0+n))*(m_0 - s_bar)^2 [Eq.12]"]
        upd_wf["Cap nhat |z_{c_i}|, |v|_{z_{c_i}}, f_{z_{c_i}}^(w) [INFERRED]"]
    end

    sde_out(["Tra ve c_i [Alg.1]"])

    sde_in --> loop_k
    loop_k -->|"Yes"| p_sent_k --> p_word_k --> p_k_calc --> loop_k
    loop_k -->|"No"| p_new_calc --> do_argmax --> chk_new
    chk_new -->|"Yes"| init_ck --> upd_ni
    chk_new -->|"No"| upd_ni
    upd_ni --> upd_wf --> sde_out
```

## Luồng dữ liệu và shape

```mermaid
flowchart LR
    txt["Raw Short Text d_i<br/>String [Sec.3.1]"]
    toks["Word Bag W^(i)<br/>Shape: [|d_i|] tokens [Sec.3.1]"]
    s_val["Sentiment Score s_i<br/>Shape: [1] float [Sec.4.1]"]
    probs["Candidate Cluster Probs p<br/>Shape: [K + 1] [Alg.1]"]
    c_id["Cluster Assignment c_i<br/>Shape: [1] int in 1..K+1 [Alg.1]"]
    c_params["Cluster Posterior State<br/>Psi_k: [K, 4], WordFreq: [K, |V|] sparse [Sec.4.2]"]

    txt -->|"Tokenization"| toks
    txt -->|"VADER Sentiment"| s_val
    toks -->|"Dirichlet-Mult Eq.13"| probs
    s_val -->|"Student-t Eq.11"| probs
    probs -->|"CRP Eq.9 + argmax"| c_id
    c_id -->|"NiChi^2 Update Eq.12"| c_params
```

## Xử lý biên và lỗi

```mermaid
flowchart TD
    s_edge_in(["Cac tinh huong bien trong SDE"])
    sc1{"Van ban binh luan dai<br/>(khong phai short text)? [Sec.3.1]"}
    sa1["Tach thanh cac doan ngan hon<br/>de thoa gia thiet 1 van ban = 1 cum [Sec.3.1]"]
    sc2{"Quan diem hoan toan moi<br/>xuat hien (c_i == K + 1)? [Eq.9, Alg.1]"}
    sa2["Tu dong tao cum moi voi prior Psi_0;<br/>khong can biet truoc so cum K [Sec.3.2]"]
    sc3{"Thieu tri thuc tien nghiem<br/>ve cam xuc (weak prior)? [Sec.5.3.3]"}
    sa3["Dat m_0 = 0, v_0 = 1, lambda_0 <= 1<br/>chi can tinh chinh lambda_0 va eps_0 [Sec.5.3.3]"]
    sc4{"Du lieu it tinh chu quan<br/>(vi du: tieu de tin tuc)? [Sec.5.3.1]"}
    sa4["Muc cai thien tu SDE nho hon nhung<br/>van khong lam giam hieu nang goc [Sec.5.3.1]"]
    s_edge_done(["Tiep tuc luong one-pass"])

    s_edge_in --> sc1
    sc1 -->|"Yes"| sa1 --> s_edge_done
    sc1 -->|"No"| sc2
    sc2 -->|"Yes"| sa2 --> s_edge_done
    sc2 -->|"No"| sc3
    sc3 -->|"Yes"| sa3 --> s_edge_done
    sc3 -->|"No"| sc4
    sc4 -->|"Yes"| sa4 --> s_edge_done
    sc4 -->|"No"| s_edge_done
```

# 5. Incremental GMM Clustering & Anomaly Detection (Entropy-Based Sketch Memory)

## Tổng quan pipeline

```mermaid
flowchart TD
    %% Bhanderi & Bhatnagar (2024) - Incremental GMM with Entropy & Anomaly Detection
    in_chunk(["Data chunk X_i: [N_chunk, n] tai thoi diem t_i<br/>Params: K (overestimated), tau_M=3.0 [Alg.1, Sec.III]"])
    fit_gmm["Chay GMM tren X_i -> Chunk signatures<br/>C_1..C_k: (Mean:[n], Cov:[n,n], NumPoints:[1]) [Alg.1]"]
    chk_first{"La chunk dau tien X_1?<br/>[Alg.1, Sec.III-A]"}
    init_base["Khoi tao Base_signature = {C_1..C_K}<br/>trong Sketch Memory [Alg.1]"]
    merge_step["Temporal Module: Tim 4 base clusters gan nhat<br/>Gop theo tieu chi entropy (Delta_e1, Delta_e2)<br/>hoac them moi vao Base_signature [Alg.1, Sec.III-B1]"]
    anom_new["Anomaly Detection: Tinh Mahalanobis distance<br/>Luu diem co dist > 3.0 vao Sketch; Xoa raw data X_i [Alg.1, Sec.III-C]"]
    anom_rev["Cap nhat temporal Mahalanobis profile<br/>cho moi anomaly cu trong Sketch [Sec.III-D, III-E]"]
    comp_chk{"Base_signature qua lon<br/>hoac co User Query? [Sec.III-B2]"}
    comp_mod["Compression Module: Gop cac base clusters<br/>va cap nhat compression anomaly profile [Sec.III-B2, III-E]"]
    out_sketch(["Output: Temporal Signature & Anomaly Profiles [Alg.1]"])

    in_chunk --> fit_gmm --> chk_first
    chk_first -->|"Yes"| init_base --> anom_new
    chk_first -->|"No"| merge_step --> anom_new
    anom_new --> anom_rev --> comp_chk
    comp_chk -->|"Yes"| comp_mod --> out_sketch
    comp_chk -->|"No"| out_sketch
```

## Luồng chi tiết bước 1: Merging of Cluster Signatures (Temporal Module)

```mermaid
flowchart TD
    %% Note: Eq.3 in paper omits division by P_NumPoints; Alg.1 uses Delta_e1<0 & Delta_e2<5 while Sec.III-B1 uses 5%/10% rules
    m_in(["Input: Chunk clusters C_1..C_k, Base clusters B_1..B_m [Sec.III-B1]"])
    loop_cj{"Con chunk cluster C_j?<br/>[Sec.III-B1]"}
    find_4["Tim 4 base clusters gan C_j nhat<br/>theo Euclidean distance giua centroids [Sec.III-B1, Alg.1]"]

    subgraph sg_eval4 ["Danh gia 4 ung vien gop P = merge(B_i, C_j) [Eq.1-5, Sec.III-B1]"]
        calc_p["P_NumPoints = B_NumPoints_i + C_NumPoints_j [Eq.2]<br/>Tinh P_Mean [Eq.3] va P_Cov [Eq.4]"]
        calc_ent["e1 = entropy(B_i) [Eq.1], e2 = entropy(C_j),<br/>e = (n/2)*log2((2*pi*e) + log2(|P_Cov|)) [Eq.5]"]
        calc_de["Delta_e1 = ((e - e1)/e1)*100<br/>Delta_e2 = ((e - e2)/e2)*100 [Sec.III-B1]"]
        size_chk{"C_NumPoints_j >= 10?<br/>[Sec.III-B1]"}
        crit_ge10{"Delta_e1 < 5% AND<br/>Delta_e2 < 10%? [Sec.III-B1]"}
        crit_lt10{"Delta_e1 < 10%?<br/>[Sec.III-B1]"}
    end

    has_cand{"Co it nhat 1 ung vien<br/>thoa dieu kien gop? [Sec.III-B1]"}
    pick_best["Chon cap co Delta_e1 nho nhat;<br/>neu hoa chon Delta_e2 nho nhat; neu van hoa chon ngau nhien [Sec.III-B1]"]
    do_merge["Cap nhat B_i <- P va ghi nhan timestamp t_i<br/>(cho Concept Drift tracking) [Sec.III-B1, III-F]"]
    add_new["Them C_j lam thanh vien moi cua Base_signature [Sec.III-B1]"]
    m_out(["Tiep: Anomaly Detection [Alg.1]"])

    m_in --> loop_cj
    loop_cj -->|"Yes"| find_4 --> calc_p --> calc_ent --> calc_de --> size_chk
    size_chk -->|"Yes"| crit_ge10
    size_chk -->|"No"| crit_lt10
    crit_ge10 --> has_cand
    crit_lt10 --> has_cand
    has_cand -->|"Yes"| pick_best --> do_merge --> loop_cj
    has_cand -->|"No"| add_new --> loop_cj
    loop_cj -->|"No"| m_out
```

## Luồng chi tiết bước 2: Anomaly Detection và Compression Module

```mermaid
flowchart TD
    a_in(["Input: Raw points trong X_i, Updated Base_signature, Sketch Anomalies [Sec.III-C, III-D]"])

    subgraph sg_anom ["Phat hien & Cap nhat Anomaly [Alg.1 lines 17-23, Sec.III-C, III-D]"]
        loop_pt{"Con diem x in X_i?<br/>[Alg.1]"}
        calc_md["Tinh Mahalanobis distance tu tam cum<br/>(cum da gop neu C_j duoc gop, hoac cum C_j) [Sec.III-C]"]
        chk_md{"MahalanobisDist > 3.0?<br/>[Alg.1, Sec.III-C]"}
        save_anom["Luu (x, cluster_id, score, t_i) vao Sketch [Sec.III-D]"]
        del_raw["Xoa diem raw x khoi bo nho [Alg.1]"]
        rev_old["Voi moi anomaly cu trong Sketch: tinh lai min Mahalanobis<br/>voi Base_signature moi & ghi temporal profile [Sec.III-D, III-E]"]
    end

    subgraph sg_comp ["Compression Module (On-demand) [Sec.III-B2, III-E]"]
        comp_loop{"So cum > muc mong muon?<br/>[Sec.III-B2]"}
        find_4b["Voi moi B_i: tim 4 base clusters gan nhat;<br/>tinh Delta_e1, Delta_e2 [Sec.III-B2]"]
        chk_cmerge{"Co cap thoa nguong nen<br/>(bat dau Delta_e1 < 0 & Delta_e2 < 0)? [Sec.III-B2]"}
        merge_b["Gop cap base clusters tot nhat;<br/>tinh lai anomaly scores -> compression profile [Sec.III-E]"]
        relax_thr["Noi long nguong Delta_e1, Delta_e2 [Sec.III-B2]"]
    end

    a_out(["Output: Compressed Clusters & Anomaly Profiles [Sec.III-E]"])

    a_in --> loop_pt
    loop_pt -->|"Yes"| calc_md --> chk_md
    chk_md -->|"Yes"| save_anom --> del_raw --> loop_pt
    chk_md -->|"No"| del_raw
    loop_pt -->|"No"| rev_old --> comp_loop
    comp_loop -->|"Yes"| find_4b --> chk_cmerge
    chk_cmerge -->|"Yes"| merge_b --> comp_loop
    chk_cmerge -->|"No"| relax_thr --> comp_loop
    comp_loop -->|"No"| a_out
```

## Luồng dữ liệu và shape

```mermaid
flowchart LR
    chunk["Data Chunk X_i<br/>Shape: [N_chunk, n] [Sec.III-A]"]
    csig["Chunk Signatures C_1..C_k<br/>Mean:[k,n], Cov:[k,n,n], Count:[k] [Sec.III-B1]"]
    bsig["Sketch Base Signatures B_1..B_m<br/>Mean:[m,n], Cov:[m,n,n], Count:[m]<br/>Full covariance matrices [Sec.I, III-A]"]
    anom["Sketch Anomalies List<br/>Coords:[A,n], Temporal:[A,T], Comp:[A,M] [Sec.III-E]"]
    final_c["Compressed Clusters<br/>Shape: m' < m signatures [Sec.III-B2]"]

    chunk -->|"GMM(K)"| csig
    csig -->|"4-NN + Entropy Merge Eq.1-5"| bsig
    chunk -->|"Mahalanobis > 3.0"| anom
    bsig -->|"Re-evaluate min Mahalanobis"| anom
    bsig -->|"Compression Module"| final_c
    final_c -->|"Update Compression Profile"| anom
```

## Tương tác giữa các thành phần

```mermaid
sequenceDiagram
    participant Stream as Data Stream (Chunks)
    participant Temp as Temporal Module (Alg.1)
    participant Sketch as Sketch Memory
    participant Comp as Compression Module
    participant User as User Query

    loop Moi chunk X_i tai t_i [Alg.1]
        Stream->>Temp: Gui X_i: [N_chunk, n]
        Temp->>Temp: Chay GMM(K) tao C_1..C_k
        Temp->>Sketch: Truy van 4 base clusters gan nhat
        Sketch-->>Temp: Tra ve 4 ung vien B_i
        Temp->>Sketch: Gop hoac them moi cluster signature + timestamp
        Temp->>Sketch: Luu anomalies moi (Mahalanobis > 3.0) & xoa raw X_i
        Temp->>Sketch: Tinh lai temporal Mahalanobis cho moi anomaly cu
    end
    opt User Query hoac so cum qua lon [Sec.III-B2]
        User->>Comp: Yeu cau nen ve so cum mong muon
        Comp->>Sketch: Doc Base_signature & Anomalies
        Comp->>Comp: Lap gop theo entropy & noi long nguong
        Comp->>Sketch: Ghi compression profile cua anomalies
        Comp-->>User: Tra ve compressed clusters & profiles
    end
```

## Xử lý biên và lỗi

```mermaid
flowchart TD
    b_edge_in(["Cac tinh huong bien trong Incremental GMM Sketch"])
    bc1{"Nhieu base clusters cung thoa<br/>dieu kien gop cho C_j? [Sec.III-B1]"}
    ba1["Chon Delta_e1 nho nhat -> hoa chon Delta_e2<br/>nho nhat -> van hoa chon ngau nhien [Sec.III-B1]"]
    bc2{"Chunk cluster C_j co it hon<br/>10 diem du lieu? [Sec.III-B1]"}
    ba2["Ap dung nguong noi long:<br/>chi yeu cau Delta_e1 < 10% [Sec.III-B1]"]
    bc3{"Diem binh thuong luc den nhung<br/>tro thanh anomaly ve sau? [Sec.IV-E]"}
    ba3["Co the bi mat do raw data da xoa;<br/>giam nguong Mahalanobis de luu nhieu ung vien hon [Sec.IV-E]"]
    bc4{"So luong base clusters tang<br/>khong gioi han? [Sec.III-B1]"}
    ba4["Kich hoat Compression Module de gop<br/>cac base clusters [Sec.III-B2]"]
    b_edge_done(["Tiep tuc xu ly"])

    b_edge_in --> bc1
    bc1 -->|"Yes"| ba1 --> b_edge_done
    bc1 -->|"No"| bc2
    bc2 -->|"Yes"| ba2 --> b_edge_done
    bc2 -->|"No"| bc3
    bc3 -->|"Yes"| ba3 --> b_edge_done
    bc3 -->|"No"| bc4
    bc4 -->|"Yes"| ba4 --> b_edge_done
    bc4 -->|"No"| b_edge_done
```

# 6. OGMC (Online Gaussian Mixture-Based Face Clustering)

## Tổng quan pipeline

```mermaid
flowchart TD
    %% Montero et al. (2021) - OGMC
    in_face(["Incoming face image -> DNN Face Model<br/>Normalized f-vector S_i: [N] (512 or 256) [Sec.III-A, Fig.2]"])
    s1_e["Stage 1 E-Step (GPU): Tinh Euclidean dist(S_i, C*_j)<br/>CPU: Tim minIdx [Eq.9, Fig.6]"]
    s1_chk{"dist[minIdx] <= thr_f?<br/>[Fig.6, Sec.III-E]"}
    s1_upd["Stage 1 M-Step: Cap nhat cluster[minIdx]<br/>SC += S_i, C* = SC / ||SC||_2, ns += 1 [Eq.8, Fig.6]"]
    s1_new["Stage 1 M-Step: Tao New Cluster (ns=1)<br/>Kiem tra ket noi yeu (thr_wc) voi robust cluster [Fig.6]"]
    s2_recl["Stage 2: Iterative Cluster Reclustering<br/>Thu Fuse hoac Connect uIdx voi cac cum khac [Fig.7]"]
    chk_conn["Check Connections: Xoa ket noi het han<br/>hoac yeu nhat neu vuot nc_max [Sec.III-C, III-E]"]
    extract["Recursive Extraction: Duyet sIdx & cIdx<br/>gop cac cum ket noi thanh Identities I_i [Sec.III-E]"]
    out_db(["Output: Updated Database D_i = (C_i, I_i) [Eq.1]"])

    in_face --> s1_e --> s1_chk
    s1_chk -->|"Yes"| s1_upd --> s2_recl --> chk_conn --> extract --> out_db
    s1_chk -->|"No"| s1_new --> chk_conn
```

## Luồng chi tiết bước 1: Stage 1 — Sample Clustering

```mermaid
flowchart TD
    s1_in(["Input: New sample S_i: [N], Database C [Fig.6]"])

    subgraph sg_s1_e ["Expectation Step [Fig.6, Sec.III-E]"]
        gpu_dist["GPU: Tinh dist(S_i, C*_j) = ||S_i - C*_j||_2<br/>= sqrt(2*(1 - cosSim)) cho moi cluster j [Eq.9]"]
        cpu_min["Copy dist sang RAM; CPU tim minIdx [Sec.III-E, Fig.6]"]
    end

    subgraph sg_s1_m ["Maximization Step [Fig.6, Sec.III-E]"]
        chk_thrf{"dist[minIdx] <= thr_f?<br/>[Fig.6]"}
        upd_cl["Cap nhat cluster[minIdx] voi S_i:<br/>SC += S_i; C* = SC / ||SC||_2; ns += 1; them sIdx [Eq.8]"]
        goto_s2(["Tiep: xem so do Stage 2 Cluster Reclustering [Fig.6]"])
        new_cl["Tao New Cluster voi C* = S_i, ns = 1 [Fig.6]"]
        chk_wc{"dist[minIdx] <= thr_wc<br/>AND ns[minIdx] >= ns_r? [Fig.6]"}
        conn_new["Ket noi New Cluster voi cluster[minIdx] [Fig.6]"]
        run_cc1["Check connections (gioi han nc_max) [Fig.6]"]
    end

    s1_done(["Ket thuc Stage 1 [Fig.6]"])

    s1_in --> gpu_dist --> cpu_min --> chk_thrf
    chk_thrf -->|"Yes"| upd_cl --> goto_s2
    chk_thrf -->|"No"| new_cl --> chk_wc
    chk_wc -->|"Yes"| conn_new --> run_cc1 --> s1_done
    chk_wc -->|"No"| s1_done
```

## Luồng chi tiết bước 2: Stage 2 — Cluster Reclustering

```mermaid
flowchart TD
    s2_in(["Input: Updated cluster uIdx [Fig.7]"])

    subgraph sg_s2_e ["Expectation Step [Fig.7, Sec.III-E]"]
        s2_dist["GPU: Tinh dist(C*[uIdx], C*[j]) voi moi j != uIdx [Fig.7]"]
        s2_min["CPU: Tim minIdx (hoac next minIdx) [Sec.III-E, Fig.7]"]
    end

    subgraph sg_s2_m ["Maximization Step [Fig.7, Sec.III-C, III-E]"]
        chk_rob{"ns[uIdx] >= ns_r?<br/>(uIdx la Robust?) [Fig.7]"}

        %% Non-robust branch
        nr_f{"dist[minIdx] <= thr_f?<br/>[Fig.7]"}
        nr_fuse["Fuse cluster[uIdx] va cluster[minIdx]<br/>Cap nhat C*, SC, ns, sIdx [Fig.7]"]
        nr_wc{"dist[minIdx] <= thr_wc<br/>AND ns[minIdx] >= ns_r? [Fig.7]"}
        nr_conn["Connect cluster[uIdx] toi cluster[minIdx] [Fig.7]"]

        %% Robust branch
        r_f{"dist[minIdx] <= thr_f<br/>AND ns[minIdx] < ns_r? [Fig.7]"}
        r_fuse["Fuse cluster[uIdx] va cluster[minIdx]<br/>(chi gop robust voi non-robust) [Sec.III-C, Fig.7]"]
        r_sc{"dist[minIdx] <= thr_sc?<br/>[Fig.7]"}
        r_conn_sc["Connect cluster[uIdx] toi cluster[minIdx] [Fig.7]"]
        r_wc{"dist[minIdx] <= thr_wc<br/>AND ns[minIdx] < ns_r? [Fig.7]"}
        r_conn_wc["Connect cluster[uIdx] toi cluster[minIdx] [Fig.7]"]
    end

    s2_cc["Check connections: Kiem tra tinh hop le<br/>& gioi han nc_max cho uIdx va cac cum lien ket [Sec.III-E, Fig.7]"]
    s2_done(["Ket thuc Stage 2 [Fig.7]"])

    s2_in --> s2_dist --> s2_min --> chk_rob

    chk_rob -->|"No (Non-robust)"| nr_f
    nr_f -->|"Yes"| nr_fuse --> s2_dist
    nr_f -->|"No"| nr_wc
    nr_wc -->|"Yes"| nr_conn --> s2_cc
    nr_wc -->|"No"| s2_cc

    chk_rob -->|"Yes (Robust)"| r_f
    r_f -->|"Yes"| r_fuse --> s2_dist
    r_f -->|"No"| r_sc
    r_sc -->|"Yes"| r_conn_sc --> s2_min
    r_sc -->|"No"| r_wc
    r_wc -->|"Yes"| r_conn_wc --> s2_min
    r_wc -->|"No"| s2_cc

    s2_cc --> s2_done
```

## Luồng dữ liệu và shape

```mermaid
flowchart LR
    img["Face Image<br/>112x112 aligned [Sec.IV-B]"]
    fvec["Normalized f-vector S_i<br/>Shape: [N], ||S_i||_2 = 1 [Sec.III-A]"]
    gpu_c["GPU Centroids Matrix C*<br/>Shape: [K_curr, N] [Sec.III-E]"]
    dists["Distance Vector dist<br/>Shape: [K_curr] (GPU -> RAM) [Sec.III-E]"]
    cl_struct["Cluster Records C<br/>(C*:[N], SC:[N], ns, sIdx, cIdx, cDist) [Sec.III-D]"]
    id_out["Identity Clusters I_i<br/>Connected trees of clusters [Sec.III-C, III-E]"]

    img -->|"ResNet100 / ArcFace"| fvec
    fvec -->|"Parallel L2 dist on GPU"| dists
    gpu_c -->|"Parallel L2 dist on GPU"| dists
    dists -->|"CPU argmin + EM Stage 1 & 2"| cl_struct
    cl_struct -->|"Sync updated C* to GPU"| gpu_c
    cl_struct -->|"Recursive DFS/BFS on cIdx"| id_out
```

## Tương tác giữa các thành phần

```mermaid
sequenceDiagram
    participant Queue as F-Vectors Queue
    participant CPU as CPU (EM Logic & DB)
    participant GPU as GPU Memory (Centroids C*)
    participant Conn as Check Connections

    loop Moi mau S_i tu hang doi [Fig.2, Sec.III-E]
        Queue->>CPU: Lay f-vector S_i: [N]
        CPU->>GPU: Gui S_i tinh Euclidean dist song song [Sec.III-E]
        GPU-->>CPU: Copy mang dist: [K_curr] ve RAM
        CPU->>CPU: Tim minIdx va cap nhat / tao cluster
        CPU->>GPU: Cap nhat centroid C* moi tren GPU
        opt Neu cap nhat cluster cu (uIdx) [Fig.6, Fig.7]
            loop Stage 2 Reclustering [Fig.7]
                CPU->>GPU: Tinh dist(C*[uIdx], all C*)
                GPU-->>CPU: Tra ve mang dist
                CPU->>CPU: Fuse hoac Connect theo luat Robust [Sec.III-C]
            end
        end
        CPU->>Conn: Goi Check connections [Sec.III-E]
        Conn-->>CPU: Da xoa ket noi khong hop le / vuot nc_max
    end
```

## Máy trạng thái của Cluster

```mermaid
stateDiagram-v2
    [*] --> NonRobust : Tao cum moi (ns = 1 < ns_r) [Sec.III-C]
    NonRobust --> NonRobust : Nhan them mau / Fuse nhung ns < ns_r
    NonRobust --> NonRobustConnected : Connect toi 1 Robust cluster (dist <= thr_wc) [Sec.III-C]
    NonRobustConnected --> NonRobust : Ket noi bi xoa khi Check connections [Sec.III-E]
    NonRobust --> Robust : ns >= ns_r sau khi cap nhat / fuse [Sec.III-C]
    NonRobustConnected --> Robust : ns >= ns_r [Sec.III-C]
    NonRobust --> Absorbed : Bi Fuse vao cluster khac [Fig.7]
    Robust --> Robust : Cap nhat mau / Fuse voi NonRobust / Connect (<= nc_max) [Sec.III-C]
    Absorbed --> [*]
```

## Vòng lặp huấn luyện (Tinh chỉnh 5 tham số bằng Grid Search)

```mermaid
flowchart TD
    tune_in(["Input: Labeled training features (cung DNN model)<br/>Fixed ban dau: ns_r=4, nc_r=10, step=0.1 [Sec.IV-A]"])

    subgraph sg_g1 ["Iterative Grid Search cho (thr_wc, thr_f, thr_sc) [Sec.IV-A]"]
        g1_loop{"iter < 4 (den resolution 0.0125)?<br/>[Sec.IV-A]"}
        g1_eval["Chay song song OGMC tren luoi thoa:<br/>thr_wc < thr_f < thr_sc (trong [0.0, 2.0]) [Sec.IV-A]"]
        g1_halve["Chon bo nguong tot nhat (BCubed F & time);<br/>Giam nua grid size: step <- step / 2 [Sec.IV-A]"]
    end

    subgraph sg_g2 ["Single Grid Search cho (ns_r, nc_r) [Sec.IV-A]"]
        g2_eval["Co dinh 3 nguong khoang cach;<br/>Quet ns_r in {3,4,5,6} x nc_r in {5,10,15,20,25} (20 cells) [Sec.IV-A]"]
    end

    tune_out(["Output: 5 tham so toi uu (thr_f, thr_wc, thr_sc, ns_r, nc_r) [Sec.IV-A]"])

    tune_in --> g1_loop
    g1_loop -->|"Yes"| g1_eval --> g1_halve --> g1_loop
    g1_loop -->|"No"| g2_eval --> tune_out
```

## Xử lý biên và lỗi

```mermaid
flowchart TD
    o_edge_in(["Cac tinh huong bien trong OGMC"])
    oc1{"Hai Robust clusters gan nhau?<br/>[Sec.III-C]"}
    oa1["CAM Fuse hai robust clusters;<br/>chi cho phep Connect neu dist <= thr_sc [Sec.III-C, Fig.7]"]
    oc2{"Outlier (Non-robust) tao cau noi sai<br/>giua 2 danh tinh? [Sec.III-C, Fig.4]"}
    oa2["Non-robust chi co toi da 1 ket noi<br/>va chi duoc noi toi Robust cluster [Sec.III-C]"]
    oc3{"Centroid doi sau Fuse lam sai ket noi<br/>hoac so ket noi > nc_max? [Sec.III-E]"}
    oa3["Check connections kiem tra lai toan bo<br/>va xoa cac ket noi yeu nhat [Sec.III-C, III-E]"]
    oc4{"Anh mat chat luong thap (< 45 px/canh)<br/>o buoc trich xuat? [Sec.IV-B]"}
    oa4["Loc bo truoc khi dua vao DNN<br/>de giu chat luong f-vector [Sec.IV-B]"]
    o_edge_done(["Tiep tuc xu ly"])

    o_edge_in --> oc1
    oc1 -->|"Yes"| oa1 --> o_edge_done
    oc1 -->|"No"| oc2
    oc2 -->|"Yes"| oa2 --> o_edge_done
    oc2 -->|"No"| oc3
    oc3 -->|"Yes"| oa3 --> o_edge_done
    oc3 -->|"No"| oc4
    oc4 -->|"Yes"| oa4 --> o_edge_done
    oc4 -->|"No"| o_edge_done
```
