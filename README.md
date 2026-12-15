# Git_stock_Analysis — 日本株 TOPIX-17 セクター別アノマリー & Qlib流ファクター分析ラボ

日本株（TOPIX-17 業種別ETF 17銘柄 ＋ 主要ベンチマーク4銘柄: `1306`, `1321`, `1343`, `1489`）を対象に、過去約18.7年分のデータを用いてセクター別月次アノマリー・Sell in May・需給イベント・ローテーション戦略バックテスト・Microsoft Qlib 流 Alpha158 × Walk-Forward LightGBM 検証を行う自動更新リポジトリです。

## ディレクトリ構成

| パス | 内容 |
| :--- | :--- |
| `index.html` | インタラクティブ・クオンツ分析Webサイト（月別セクター折れ線・ヒートマップ・散布図・バックテスト・LightGBM OOS） |
| `scripts/run_analysis.py` | 生データ取得 → 分割/配当バグ自動修復 → 統計検定 → 戦略検証 → グラフ6枚・レポート・統合JSON生成の完結パイプライン |
| `data/raw/` | Yahoo Finance 取得時の未加工 OHLCV・配当・分割データ（`RAW_1306.csv` 〜 `RAW_1633.csv`） |
| `data/processed/qlib_csv/` | 分割スパイク修復＆配当再投資トータルリターン済の Qlib `dump_bin.py` 互換 CSV（`JP1306.csv` 〜 `JP1633.csv`） |
| `data/processed/` | 各種集計 CSV・`web_payload.json`・`lgbm_summary.json` |
| `charts/` | 高解像度（180dpi）可視化 PNG グラフ 6 種 |
| `reports/` | 確定 Markdown レポート (`report_clean.md`) および静的グラフ完全 HTML (`jp_sector_qlib_report.html`) |
| `.github/workflows/monthly_update.yml` | 毎月1日 09:30 JST に自動実行して全データ・画像・サイトを上書き更新する GitHub Actions ワークフロー |

## ローカル実行方法

```bash
pip install -r requirements.txt
python scripts/run_analysis.py
python -m http.server 8000
```

## 月次自動更新の仕組み

GitHub Actions (`.github/workflows/monthly_update.yml`) が毎月1日 09:30 JST（`00:30 UTC`）に自動起動し、以下を実行します。
1. 最新株価・配当データを取得して `data/raw/` および `data/processed/` を上書き再計算
2. 銘柄数・ファイル数の欠損バリデーションを実行（異常時はコミットを中止して既存データを保護）
3. 差分がある場合のみ自動コミット＆プッシュし、GitHub Pages を最新データへ自動反映
