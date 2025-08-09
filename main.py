# champions_league_analysis.py
# Phân tích dữ liệu Champions League theo ĐỘI & CẦU THỦ
# - Đặt file này cùng thư mục với các CSV: attacking.csv, attempts.csv, defending.csv,
#   disciplinary.csv, distributon.csv hoặc distribution.csv, goalkeeping.csv, goals.csv, key_stats.csv
# - Chạy: python champions_league_analysis.py

import os
import re
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============== Config ==============
DATA_DIR = Path(".")  # cùng hàng với file code và các file CSV
OUTPUT_DIR = DATA_DIR / "outputs_champions_league"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_FILES = [
    "attacking.csv",
    "attempts.csv",
    "defending.csv",
    "disciplinary.csv",
    "distributon.csv",   # chấp nhận cả tên sai chính tả
    "distribution.csv",
    "goalkeeping.csv",
    "goals.csv",
    "key_stats.csv",
]

# ============== Helpers ==============
def find_existing_files(base_dir: Path, candidates):
    existed = []
    for name in candidates:
        p = base_dir / name
        if p.exists():
            existed.append(p)
    cleaned, seen = [], set()
    for p in existed:
        norm = "distribution.csv" if p.name in {"distributon.csv", "distribution.csv"} else p.name
        if norm in seen:
            continue
        seen.add(norm)
        cleaned.append(p)
    return cleaned

def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^\w_]", "", regex=True)
    )
    return df

def pick_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def ensure_numeric(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def group_numeric(df: pd.DataFrame, by_col: str) -> pd.DataFrame:
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if by_col in num_cols:
        num_cols.remove(by_col)
    if not num_cols:
        return pd.DataFrame()
    g = df.groupby(by_col, dropna=False)[num_cols].sum(min_count=1).reset_index()
    return g

def left_join(df_left, df_right, key):
    if df_left is None or df_left.empty:
        return df_right
    if df_right is None or df_right.empty:
        return df_left
    return df_left.merge(df_right, on=key, how="outer")

TEAM_KEYS = ["team", "squad", "club"]
PLAYER_KEYS = ["player", "name", "player_name"]

GOALS_SYNS = ["goals", "goals_scored", "g", "gf"]
SHOTS_SYNS = ["shots", "total_shots", "sh", "shots_total"]
SOT_SYNS = ["shots_on_target", "sot", "shots_on_target_total"]
ASSISTS_SYNS = ["assists", "a"]
XG_SYNS = ["xg", "expected_goals"]
XA_SYNS = ["xa", "expected_assists"]

TACKLE_SYNS = ["tackles", "tkl", "tackles_total"]
CLEAR_SYNS = ["clearances", "clr"]
INTERCEPT_SYNS = ["interceptions", "int"]
BLOCK_SYNS = ["blocks", "blk"]

YELLOW_SYNS = ["yellow_cards", "y_cards", "yellow"]
RED_SYNS = ["red_cards", "r_cards", "red"]
FOULS_SYNS = ["fouls", "fouls_committed"]

SAVES_SYNS = ["saves", "sv"]
GA_SYNS = ["goals_against", "ga", "conceded"]
CLEAN_SHEET_SYNS = ["clean_sheets", "cs"]
SAVE_PCT_SYNS = ["save_percentage", "sv_pct", "save_pct"]

MINUTES_SYNS = ["minutes", "mins", "min"]
MATCH_SYNS = ["matches", "apps", "appearances", "games"]

def build_unified(loaded, by="team"):
    key_candidates = TEAM_KEYS if by == "team" else PLAYER_KEYS
    master = None

    for name, df in loaded.items():
        key = pick_col(df, key_candidates)
        if not key:
            continue

        syns = GOALS_SYNS + SHOTS_SYNS + SOT_SYNS + ASSISTS_SYNS + XG_SYNS + XA_SYNS + \
               TACKLE_SYNS + CLEAR_SYNS + INTERCEPT_SYNS + BLOCK_SYNS + \
               YELLOW_SYNS + RED_SYNS + FOULS_SYNS + \
               SAVES_SYNS + GA_SYNS + CLEAN_SHEET_SYNS + SAVE_PCT_SYNS + \
               MINUTES_SYNS + MATCH_SYNS
        df = ensure_numeric(df, [c for c in syns if c in df.columns])

        g = group_numeric(df, key)
        if g is None or g.empty:
            continue

        rename_map = {c: f"{name}__{c}" for c in g.columns if c != key}
        g = g.rename(columns=rename_map)

        master = left_join(master, g, key)

    if master is None:
        return pd.DataFrame()

    def find_any(syn_list):
        for col in master.columns:
            base = col.split("__", 1)[-1]
            if base in syn_list:
                return col
        return None

    col_goals = find_any(GOALS_SYNS)
    col_shots = find_any(SHOTS_SYNS)
    col_sot = find_any(SOT_SYNS)
    col_saves = find_any(SAVES_SYNS)
    col_ga = find_any(GA_SYNS)
    col_cs = find_any(CLEAN_SHEET_SYNS)
    col_matches = find_any(MATCH_SYNS)
    col_minutes = find_any(MINUTES_SYNS)

    if col_goals and col_shots and "derived__conversion_rate" not in master.columns:
        master["derived__conversion_rate"] = np.where(master[col_shots] > 0, master[col_goals] / master[col_shots], np.nan)
    if col_sot and col_shots and "derived__sot_rate" not in master.columns:
        master["derived__sot_rate"] = np.where(master[col_shots] > 0, master[col_sot] / master[col_shots], np.nan)
    if col_saves and col_ga and "derived__save_pct" not in master.columns:
        master["derived__save_pct"] = np.where((master[col_saves] + master[col_ga]) > 0,
                                               master[col_saves] / (master[col_saves] + master[col_ga]), np.nan)
    if col_goals and col_matches and "derived__goals_per_match" not in master.columns:
        master["derived__goals_per_match"] = np.where(master[col_matches] > 0, master[col_goals] / master[col_matches], np.nan)
    if col_minutes and col_goals and "derived__goals_per_90" not in master.columns:
        master["derived__goals_per_90"] = np.where(master[col_minutes] > 0, master[col_goals] / (master[col_minutes] / 90.0), np.nan)

    return master

def save_bar_chart(df, label_col, value_col, title, filename):
    if df.empty or label_col not in df.columns or value_col not in df.columns:
        return
    plt.figure(figsize=(10, 6))
    df_plot = df.sort_values(value_col, ascending=True)
    plt.barh(df_plot[label_col].astype(str), df_plot[value_col].astype(float))
    plt.xlabel(value_col)
    plt.ylabel(label_col)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()

def save_scatter(df, x_col, y_col, title, filename, annotate_top=10, label_col=None):
    if df.empty or x_col not in df.columns or y_col not in df.columns:
        return
    plt.figure(figsize=(8, 6))
    plt.scatter(df[x_col].astype(float), df[y_col].astype(float))
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(title)
    if label_col and annotate_top > 0:
        top = df.sort_values(y_col, ascending=False).head(annotate_top)
        for _, row in top.iterrows():
            plt.annotate(str(row[label_col]), (row[x_col], row[y_col]), xytext=(5, 5), textcoords="offset points", fontsize=8)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()

def save_correlation_heatmap(df, title, filename, max_cols=25):
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] == 0:
        return
    if num.shape[1] > max_cols:
        num = num.iloc[:, :max_cols]
    corr = num.corr(numeric_only=True)
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, aspect='auto')
    plt.colorbar()
    plt.title(title)
    plt.xticks(ticks=np.arange(len(corr.columns)), labels=corr.columns, rotation=90, fontsize=7)
    plt.yticks(ticks=np.arange(len(corr.index)), labels=corr.index, fontsize=7)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=150)
    plt.close()

def top_n(df: pd.DataFrame, value_cols, label, n=10):
    result_frames = []
    for syns, nice_name in value_cols:
        col = None
        for c in df.columns:
            if c.split("__", 1)[-1] in syns:
                col = c
                break
        if col is None:
            continue
        tmp = df[[df.columns[0], col]].copy()
        tmp = tmp.rename(columns={df.columns[0]: label, col: nice_name})
        tmp = tmp.sort_values(by=nice_name, ascending=False).head(n)
        result_frames.append(tmp.reset_index(drop=True))
    return result_frames

def main():
    files = find_existing_files(DATA_DIR, CANDIDATE_FILES)
    if not files:
        raise FileNotFoundError("Không tìm thấy các file CSV trong thư mục hiện tại.")

    loaded = {}
    for p in sorted(files, key=lambda x: x.name.lower()):
        try:
            df = pd.read_csv(p)
        except Exception:
            try:
                df = pd.read_csv(p, encoding="utf-16")
            except Exception:
                df = pd.read_csv(p, encoding="latin-1")
        df = clean_columns(df)
        loaded[p.stem.lower()] = df

    manifest = pd.DataFrame({
        "file": [p.name for p in files],
        "rows": [len(loaded[p.stem.lower()]) for p in files],
        "columns": [",".join(loaded[p.stem.lower()].columns[:15]) + ("..." if loaded[p.stem.lower()].shape[1] > 15 else "")
                    for p in files]
    })
    manifest.to_csv(OUTPUT_DIR / "manifest.csv", index=False)

    team_df = build_unified(loaded, by="team")
    player_df = build_unified(loaded, by="player")
    if not team_df.empty:
        team_df.to_csv(OUTPUT_DIR / "unified_team_level.csv", index=False)
    if not player_df.empty:
        player_df.to_csv(OUTPUT_DIR / "unified_player_level.csv", index=False)

    team_tops = []
    player_tops = []

    if not team_df.empty:
        team_tops = top_n(
            team_df,
            value_cols=[
                (GOALS_SYNS, "Goals"),
                (SHOTS_SYNS, "Shots"),
                (SOT_SYNS, "Shots on Target"),
                (ASSISTS_SYNS, "Assists"),
                (CLEAN_SHEET_SYNS, "Clean Sheets"),
                (SAVES_SYNS, "Saves"),
                (YELLOW_SYNS, "Yellow Cards"),
                (RED_SYNS, "Red Cards"),
                (["derived__conversion_rate"], "Conversion Rate"),
                (["derived__sot_rate"], "SOT Rate"),
            ],
            label="Team",
            n=10,
        )

    if not player_df.empty:
        player_tops = top_n(
            player_df,
            value_cols=[
                (GOALS_SYNS, "Goals"),
                (ASSISTS_SYNS, "Assists"),
                (SHOTS_SYNS, "Shots"),
                (SOT_SYNS, "Shots on Target"),
                (CLEAN_SHEET_SYNS, "Clean Sheets"),
                (SAVES_SYNS, "Saves"),
                (YELLOW_SYNS, "Yellow Cards"),
                (RED_SYNS, "Red Cards"),
                (["derived__goals_per_90"], "Goals per 90"),
            ],
            label="Player",
            n=10,
        )

    for i, df_ in enumerate(team_tops, start=1):
        df_.to_csv(OUTPUT_DIR / f"leaderboard_team_{i}.csv", index=False)
    for i, df_ in enumerate(player_tops, start=1):
        df_.to_csv(OUTPUT_DIR / f"leaderboard_player_{i}.csv", index=False)

    if team_tops:
        for df_ in team_tops:
            if "Goals" in df_.columns:
                save_bar_chart(df_, "Team", "Goals", "Top 10 Teams by Goals", "top10_teams_goals.png")
                break
        for df_ in team_tops:
            if "Conversion Rate" in df_.columns:
                save_bar_chart(df_, "Team", "Conversion Rate", "Top 10 Teams by Shot Conversion Rate", "top10_teams_conversion.png")
                break

    if player_tops:
        for df_ in player_tops:
            if "Goals" in df_.columns:
                save_bar_chart(df_, "Player", "Goals", "Top 10 Scorers", "top10_players_goals.png")
                break
        for df_ in player_tops:
            if "Goals per 90" in df_.columns:
                save_bar_chart(df_, "Player", "Goals per 90", "Top 10 Players by Goals per 90", "top10_players_g_per90.png")
                break

    if not team_df.empty:
        xcol = next((c for c in team_df.columns if c.split("__",1)[-1] in SHOTS_SYNS), None)
        ycol = next((c for c in team_df.columns if c.split("__",1)[-1] in GOALS_SYNS), None)
        label = team_df.columns[0]
        if xcol and ycol:
            tmp = team_df[[label, xcol, ycol]].dropna().rename(columns={xcol: "Shots", ycol: "Goals"})
            save_scatter(tmp, "Shots", "Goals", "Shots vs Goals (Teams)", "scatter_shots_vs_goals_teams.png", annotate_top=10, label_col=label)

    if not team_df.empty:
        save_correlation_heatmap(team_df, "Correlation (Team-Level)", "corr_team.png")
    if not player_df.empty:
        save_correlation_heatmap(player_df, "Correlation (Player-Level)", "corr_player.png")

    summary_lines = []
    summary_lines.append("# Champions League – Summary Highlights\n")
    summary_lines.append("Báo cáo tự động tổng hợp các bảng dữ liệu theo **đội** và **cầu thủ**, sinh các chỉ số: **conversion rate**, **shots-on-target rate**, **save%**, **goals per 90** (nếu có đủ cột).\n")
    if not team_df.empty:
        summary_lines.append("## Team-level\n")
        gcol = next((c for c in team_df.columns if c.split('__',1)[-1] in GOALS_SYNS), None)
        if gcol:
            top5 = team_df[[team_df.columns[0], gcol]].sort_values(gcol, ascending=False).head(5)
            summary_lines.append("**Top 5 đội theo số bàn thắng**:\n")
            for _, r in top5.iterrows():
                summary_lines.append(f"- {r[team_df.columns[0]]}: {int(r[gcol]) if pd.notna(r[gcol]) else 'NA'}")
            summary_lines.append("")
        svcol = "derived__save_pct" if "derived__save_pct" in team_df.columns else None
        if svcol:
            top5 = team_df[[team_df.columns[0], svcol]].sort_values(svcol, ascending=False).head(5)
            summary_lines.append("**Top 5 đội theo tỉ lệ cản phá**:\n")
            for _, r in top5.iterrows():
                val = f"{r[svcol]*100:.1f}%" if pd.notna(r[svcol]) else "NA"
                summary_lines.append(f"- {r[team_df.columns[0]]}: {val}")
            summary_lines.append("")
    if not player_df.empty:
        summary_lines.append("## Player-level\n")
        p_gcol = next((c for c in player_df.columns if c.split('__',1)[-1] in GOALS_SYNS), None)
        if p_gcol:
            top5 = player_df[[player_df.columns[0], p_gcol]].sort_values(p_gcol, ascending=False).head(5)
            summary_lines.append("**Top 5 cầu thủ ghi bàn**:\n")
            for _, r in top5.iterrows():
                summary_lines.append(f"- {r[player_df.columns[0]]}: {int(r[p_gcol]) if pd.notna(r[p_gcol]) else 'NA'}")
            summary_lines.append("")
        p_g90 = "derived__goals_per_90" if "derived__goals_per_90" in player_df.columns else None
        if p_g90:
            top5 = player_df[[player_df.columns[0], p_g90]].sort_values(p_g90, ascending=False).head(5)
            summary_lines.append("**Top 5 goals per 90**:\n")
            for _, r in top5.iterrows():
                val = f"{r[p_g90]:.2f}" if pd.notna(r[p_g90]) else "NA"
                summary_lines.append(f"- {r[player_df.columns[0]]}: {val}")
            summary_lines.append("")
    (OUTPUT_DIR / "SUMMARY.md").write_text("\n".join(summary_lines), encoding="utf-8")

if __name__ == "__main__":
    main()
