# champions_league_plus.py
# Phân tích Champions League theo ĐỘI & CẦU THỦ, tạo nhiều KPI và biểu đồ.
# Đặt file này cùng thư mục với: attacking.csv, attempts.csv, defending.csv, disciplinary.csv,
# distributon.csv hoặc distribution.csv, goalkeeping.csv, goals.csv, key_stats.csv
# Chạy: python champions_league_plus.py

import os
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============== Config ==============
DATA_DIR = Path(".")  # cùng hàng với code & CSV
OUTPUT_DIR = DATA_DIR / "outputs2_champions_league"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CSV_NAMES = [
    "attacking.csv",
    "attempts.csv",
    "defending.csv",
    "disciplinary.csv",
    "distributon.csv",   # chấp nhận tên sai
    "distribution.csv",
    "goalkeeping.csv",
    "goals.csv",
    "key_stats.csv",
]

# ============== Utils ==============
def load_csvs():
    existed = []
    for name in CSV_NAMES:
        p = DATA_DIR / name
        if p.exists():
            existed.append(p)
    # loại trùng distribution
    cleaned, seen = [], set()
    for p in existed:
        norm = "distribution.csv" if p.name in {"distributon.csv", "distribution.csv"} else p.name
        if norm in seen: 
            continue
        seen.add(norm)
        cleaned.append(p)

    loaded = {}
    for p in sorted(cleaned, key=lambda x: x.name.lower()):
        try:
            df = pd.read_csv(p)
        except Exception:
            try:
                df = pd.read_csv(p, encoding="utf-16")
            except Exception:
                df = pd.read_csv(p, encoding="latin-1")
        df.columns = (
            df.columns.str.strip()
            .str.lower()
            .str.replace(r"\s+", "_", regex=True)
            .str.replace(r"[^\w_]", "", regex=True)
        )
        loaded[p.stem.lower()] = df
    return loaded, cleaned

def ensure_numeric(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def group_numeric(df: pd.DataFrame, by_col: str) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if by_col in num_cols: num_cols.remove(by_col)
    if not num_cols: return pd.DataFrame()
    return df.groupby(by_col, dropna=False)[num_cols].sum(min_count=1).reset_index()

def left_join(a, b, key):
    if a is None or a.empty: return b
    if b is None or b.empty: return a
    return a.merge(b, on=key, how="outer")

def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def save_barh(df, label_col, value_col, title, filename):
    if df.empty or label_col not in df.columns or value_col not in df.columns: return
    plt.figure(figsize=(10,6))
    dfp = df.sort_values(value_col, ascending=True)
    plt.barh(dfp[label_col].astype(str), dfp[value_col].astype(float))
    plt.xlabel(value_col); plt.ylabel(label_col); plt.title(title)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / filename, dpi=150); plt.close()

def save_scatter(df, x_col, y_col, title, filename, label_col=None, annotate_top=10):
    if df.empty or x_col not in df.columns or y_col not in df.columns: return
    plt.figure(figsize=(8,6))
    plt.scatter(df[x_col].astype(float), df[y_col].astype(float))
    plt.xlabel(x_col); plt.ylabel(y_col); plt.title(title)
    if label_col and annotate_top>0:
        top = df.sort_values(y_col, ascending=False).head(annotate_top)
        for _, r in top.iterrows():
            plt.annotate(str(r[label_col]), (r[x_col], r[y_col]), xytext=(5,5), textcoords="offset points", fontsize=8)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / filename, dpi=150); plt.close()

def save_corr(df, title, filename, max_cols=25):
    num = df.select_dtypes(include=[np.number])
    if num.shape[1]==0: return
    if num.shape[1] > max_cols: num = num.iloc[:, :max_cols]
    corr = num.corr(numeric_only=True)
    plt.figure(figsize=(10,8))
    plt.imshow(corr, aspect='auto'); plt.colorbar(); plt.title(title)
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=7)
    plt.yticks(range(len(corr.index)), corr.index, fontsize=7)
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / filename, dpi=150); plt.close()

# ============== Column dictionaries ==============
TEAM_KEYS = ["team", "squad", "club"]
PLAYER_KEYS = ["player", "name", "player_name"]

GOALS = ["goals", "goals_scored", "g", "gf"]
ASSISTS = ["assists","a"]
SHOTS = ["shots","total_shots","sh","shots_total"]
SOT = ["shots_on_target","sot","shots_on_target_total"]
XG = ["xg","expected_goals"]; XA=["xa","expected_assists"]
MINUTES = ["minutes","mins","min"]
MATCHES = ["matches","apps","appearances","games"]

SAVES=["saves","sv"]; GA=["goals_against","ga","conceded"]; CS=["clean_sheets","cs"]
YEL=["yellow_cards","y_cards","yellow"]; RED=["red_cards","r_cards","red"]
TACK=["tackles","tkl","tackles_total"]; INT=["interceptions","int"]; CLR=["clearances","clr"]; BLK=["blocks","blk"]
DIST=["distance","distance_covered","km","km_covered"]

ALL_NUM_SYNS = GOALS+ASSISTS+SHOTS+SOT+XG+XA+MINUTES+MATCHES+SAVES+GA+CS+YEL+RED+TACK+INT+CLR+BLK+DIST

def build_unified(loaded, entity="team"):
    keys = TEAM_KEYS if entity=="team" else PLAYER_KEYS
    master = None
    for name, df in loaded.items():
        key = pick_col(df, keys)
        if not key: continue
        df = ensure_numeric(df, [c for c in ALL_NUM_SYNS if c in df.columns])
        g = group_numeric(df, key)
        if g is None or g.empty: continue
        g = g.rename(columns={c:f"{name}__{c}" for c in g.columns if c!=key})
        master = left_join(master, g, key)
    if master is None: return pd.DataFrame()

    # Derived metrics
    def first_match(syns):
        for c in master.columns:
            if c.split("__",1)[-1] in syns: return c
        return None

    c_goals = first_match(GOALS); c_shots = first_match(SHOTS); c_sot=first_match(SOT)
    c_saves = first_match(SAVES); c_ga=first_match(GA); c_cs=first_match(CS)
    c_min=first_match(MINUTES); c_match=first_match(MATCHES)
    c_xg=first_match(XG); c_xa=first_match(XA)
    c_y=first_match(YEL); c_r=first_match(RED)
    c_dist=first_match(DIST)

    if c_goals and c_shots:
        master["derived__conversion_rate"] = np.where(master[c_shots]>0, master[c_goals]/master[c_shots], np.nan)
    if c_sot and c_shots:
        master["derived__sot_rate"] = np.where(master[c_shots]>0, master[c_sot]/master[c_shots], np.nan)
    if c_saves is not None and c_ga is not None:
        den = master[c_saves].fillna(0)+master[c_ga].fillna(0)
        master["derived__save_pct"] = np.where(den>0, master[c_saves]/den, np.nan)
    if c_goals and c_match:
        master["derived__goals_per_match"] = np.where(master[c_match]>0, master[c_goals]/master[c_match], np.nan)
    if c_min and c_goals:
        master["derived__goals_per_90"] = np.where(master[c_min]>0, master[c_goals]/(master[c_min]/90.0), np.nan)
    if c_xg and c_goals:
        master["derived__finishing_plusminus"] = master[c_goals]-master[c_xg]  # >0 = dứt điểm vượt xG
    if c_y or c_r:
        y = master[c_y] if c_y else 0; r = master[c_r] if c_r else 0
        denom = master[c_match] if c_match else np.nan
        master["derived__discipline_risk_per_match"] = np.where(denom>0, (y + 2*r)/denom, np.nan)
    if c_dist and c_min:
        master["derived__distance_per_90"] = np.where(master[c_min]>0, master[c_dist]/(master[c_min]/90.0), np.nan)

    # MVP index cho player: z-score (goals + assists)
   # ...existing code...
    # MVP index cho player: z-score (goals + assists)
    if entity=="player":
        c_ass = first_match(ASSISTS)
        if c_goals or c_ass:
            g = master[c_goals] if c_goals else 0
            a = master[c_ass] if c_ass else 0
            z = (g.fillna(0) + a.fillna(0))
            # chuẩn hoá min-max để trực quan
            if z.max() > z.min():
                master["derived__mvp_index"] = (z - z.min())/(z.max()-z.min())
            else:
                master["derived__mvp_index"] = np.nan
# ...existing code...

    return master

def top_table(df, label_name, pairs, n=10):
    outs = []
    for syns, nice in pairs:
        col=None
        for c in df.columns:
            if c.split("__",1)[-1] in syns:
                col=c; break
        if col is None: continue
        t = df[[df.columns[0], col]].rename(columns={df.columns[0]:label_name, col:nice}).sort_values(nice, ascending=False).head(n)
        outs.append(t)
    return outs

def main():
    loaded, files = load_csvs()
    pd.DataFrame({
        "file":[p.name for p in files],
        "rows":[len(loaded[p.stem.lower()]) for p in files],
        "sample_cols":[",".join(loaded[p.stem.lower()].columns[:15]) for p in files]
    }).to_csv(OUTPUT_DIR/"manifest.csv", index=False)

    team = build_unified(loaded, "team")
    player = build_unified(loaded, "player")
    if not team.empty: team.to_csv(OUTPUT_DIR/"unified_team_level.csv", index=False)
    if not player.empty: player.to_csv(OUTPUT_DIR/"unified_player_level.csv", index=False)

    # ===== Leaderboards =====
    if not team.empty:
        t_leads = top_table(team,"Team",[
            (GOALS,"Goals"),(ASSISTS,"Assists"),(SHOTS,"Shots"),(SOT,"Shots on Target"),
            (CS,"Clean Sheets"),(SAVES,"Saves"),(YEL,"Yellow Cards"),(RED,"Red Cards"),
            (["derived__conversion_rate"],"Conversion Rate"),
            (["derived__sot_rate"],"SOT Rate"),
            (["derived__save_pct"],"Save%")
        ],n=10)
        for i,df_ in enumerate(t_leads,1):
            df_.to_csv(OUTPUT_DIR/f"leaderboard_team_{i}.csv", index=False)

    if not player.empty:
        p_leads = top_table(player,"Player",[
            (GOALS,"Goals"),(ASSISTS,"Assists"),(SHOTS,"Shots"),(SOT,"Shots on Target"),
            (YEL,"Yellow Cards"),(RED,"Red Cards"),
            (["derived__goals_per_90"],"Goals per 90"),
            (["derived__mvp_index"],"MVP Index")
        ],n=10)
        for i,df_ in enumerate(p_leads,1):
            df_.to_csv(OUTPUT_DIR/f"leaderboard_player_{i}.csv", index=False)

    # ===== Charts =====
    # Team: goals top10
    if not team.empty:
        for c in ["goals","goals_scored","g","gf"]:
            col = next((x for x in team.columns if x.endswith("__"+c)), None)
            if col:
                top10 = team[[team.columns[0], col]].rename(columns={team.columns[0]:"Team", col:"Goals"}).sort_values("Goals", ascending=False).head(10)
                save_barh(top10,"Team","Goals","Top 10 Teams by Goals","top10_teams_goals.png")
                break
        # scatter shots vs goals
        x = next((x for x in team.columns if x.split("__",1)[-1] in SHOTS), None)
        y = next((x for x in team.columns if x.split("__",1)[-1] in GOALS), None)
        if x and y:
            tmp = team[[team.columns[0], x, y]].dropna().rename(columns={team.columns[0]:"Team", x:"Shots", y:"Goals"})
            save_scatter(tmp,"Shots","Goals","Shots vs Goals (Teams)","scatter_shots_vs_goals_teams.png","Team",10)
        save_corr(team,"Correlation (Team-Level)","corr_team.png")

    # Player charts
    if not player.empty:
        gcol = next((x for x in player.columns if x.split("__",1)[-1] in GOALS), None)
        if gcol:
            top10p = player[[player.columns[0], gcol]].rename(columns={player.columns[0]:"Player", gcol:"Goals"}).sort_values("Goals", ascending=False).head(10)
            save_barh(top10p,"Player","Goals","Top 10 Scorers","top10_players_goals.png")
        g90 = "derived__goals_per_90"
        if g90 in player.columns:
            top10g90 = player[[player.columns[0], g90]].rename(columns={player.columns[0]:"Player"})
            top10g90 = top10g90.sort_values(g90, ascending=False).head(10)
            save_barh(top10g90,"Player",g90,"Top 10 Players by Goals/90","top10_players_g_per90.png")
        save_corr(player,"Correlation (Player-Level)","corr_player.png")

    # ===== Extra analytic tables =====
    # Discipline risk (team & player)
    for name, df in [("team",team),("player",player)]:
        if df.empty or "derived__discipline_risk_per_match" not in df.columns: continue
        out = df[[df.columns[0], "derived__discipline_risk_per_match"]].rename(
            columns={df.columns[0]:"Entity","derived__discipline_risk_per_match":"DisciplineRisk/Match"}
        ).sort_values("DisciplineRisk/Match", ascending=False)
        out.to_csv(OUTPUT_DIR/f"discipline_risk_{name}.csv", index=False)

    # GK Efficiency (team-level proxy)
    if not team.empty and "derived__save_pct" in team.columns:
        gk = team[[team.columns[0],"derived__save_pct"]].rename(columns={team.columns[0]:"Team","derived__save_pct":"Save%"}).sort_values("Save%", ascending=False)
        gk.to_csv(OUTPUT_DIR/"gk_efficiency_team.csv", index=False)
        save_barh(gk.head(10),"Team","Save%","Top 10 Teams by Save%","top10_team_savepct.png")

    # Distance per 90 (player)
    if not player.empty and "derived__distance_per_90" in player.columns:
        runners = player[[player.columns[0],"derived__distance_per_90"]].rename(columns={player.columns[0]:"Player","derived__distance_per_90":"Distance/90"})
        runners = runners.sort_values("Distance/90", ascending=False).head(15)
        runners.to_csv(OUTPUT_DIR/"top_runners_per90.csv", index=False)
        save_barh(runners,"Player","Distance/90","Top 15 Distance Covered per 90","top15_distance_per90.png")

    # Team style ratios (nếu có cột), xuất CSV để bạn tự đọc: tackles+interceptions per match, crosses per match, v.v.
    def first(df, syns):
        for c in df.columns:
            if c.split("__",1)[-1] in syns: return c
        return None

    if not team.empty:
        base = pd.DataFrame({ "Team": team.iloc[:,0] })
        base["matches"] = team[first(team, MATCHES)] if first(team,MATCHES) else np.nan
        base["shots"] = team[first(team, SHOTS)] if first(team,SHOTS) else np.nan
        base["sot"] = team[first(team, SOT)] if first(team,SOT) else np.nan
        base["goals"] = team[first(team, GOALS)] if first(team,GOALS) else np.nan
        base["tack"]  = team[first(team, TACK)] if first(team,TACK) else np.nan
        base["intc"]  = team[first(team, INT)] if first(team,INT) else np.nan
        # cố gắng tìm crosses/attacks nếu có
        crosses_col = next((c for c in team.columns if c.endswith("__crosses") or c.endswith("__cross")), None)
        attacks_col = next((c for c in team.columns if c.endswith("__attacks") or c.endswith("__attacking_moves")), None)
        base["crosses"] = team[crosses_col] if crosses_col else np.nan
        base["attacks"] = team[attacks_col] if attacks_col else np.nan

        # per match
        for c in ["shots","sot","goals","tack","intc","crosses","attacks"]:
            base[c+"_per_match"] = np.where(base["matches"]>0, base[c]/base["matches"], np.nan)
        base["pressing_actions_per_match"] = base["tack_per_match"].fillna(0) + base["intc_per_match"].fillna(0)
        base["crosses_per_attack"] = np.where(base["attacks"]>0, base["crosses"]/base["attacks"], np.nan)

        base.to_csv(OUTPUT_DIR/"team_style_ratios.csv", index=False)

    # ===== Summary =====
    lines = []
    lines.append("# Champions League – Extended Summary\n")
    # Gợi ý dựa trên Benzema 15 bàn
    try:
        ks = loaded.get("key_stats", pd.DataFrame())
        if not ks.empty and ("goals" in ks.columns or "goals_scored" in ks.columns):
            gcol = "goals" if "goals" in ks.columns else "goals_scored"
            if (ks[gcol].max()>=15) and any(ks.get("player_name", pd.Series([])).astype(str).str.contains("Benzema", case=False, na=False)):
                lines.append("- Dữ liệu khớp với mùa **UEFA Champions League 2021–22** (Benzema 15 bàn).")
    except Exception:
        pass

    if not team.empty:
        g_col = next((c for c in team.columns if c.split('__',1)[-1] in GOALS), None)
        if g_col:
            top5 = team[[team.columns[0], g_col]].sort_values(g_col, ascending=False).head(5)
            lines.append("\n## Teams – Top bàn thắng")
            for _, r in top5.iterrows():
                lines.append(f"- {r[team.columns[0]]}: {int(r[g_col]) if pd.notna(r[g_col]) else 'NA'}")
        if "derived__save_pct" in team.columns:
            top5sv = team[[team.columns[0], "derived__save_pct"]].sort_values("derived__save_pct", ascending=False).head(5)
            lines.append("\n## Goalkeeping – Save% (đội)")
            for _, r in top5sv.iterrows():
                lines.append(f"- {r[team.columns[0]]}: {r['derived__save_pct']*100:.1f}%")
    if not player.empty:
        p_g = next((c for c in player.columns if c.split('__',1)[-1] in GOALS), None)
        if p_g:
            top5p = player[[player.columns[0], p_g]].sort_values(p_g, ascending=False).head(5)
            lines.append("\n## Players – Top ghi bàn")
            for _, r in top5p.iterrows():
                lines.append(f"- {r[player.columns[0]]}: {int(r[p_g]) if pd.notna(r[p_g]) else 'NA'}")
        if "derived__goals_per_90" in player.columns:
            topg90 = player[[player.columns[0], "derived__goals_per_90"]].sort_values("derived__goals_per_90", ascending=False).head(5)
            lines.append("\n## Players – Goals/90")
            for _, r in topg90.iterrows():
                lines.append(f"- {r[player.columns[0]]}: {r['derived__goals_per_90']:.2f}")

    (OUTPUT_DIR/"SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")

if __name__ == "__main__":
    loaded, _ = load_csvs()  # for summary hook
    main()
