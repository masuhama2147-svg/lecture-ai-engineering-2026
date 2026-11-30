# 第6回 解答

実行は Codespaces ではなく手元の Mac で行った（`.env` の `GEMINI_API_KEY` を使用。回答モデルは `gemini-3.5-flash-lite`）。コードは `lec06-start` タグ（`03d0fd3`）から `lec06` ブランチを作って使った。コマンドの実行とこの文章の下書きは Claude Code に依頼し、表示された行をそのまま貼り付けている。

## 演習

<!-- [tool call] の行は、表示された行をそのまま貼り付けてください。終わらなかった STEP は、空欄のままでかまいません。 -->

- STEP 1 のツールの名前：`glossary_search_glossary`（`app.agent --list-tools` では `search_materials` の1個。`app.mcp_agent --list-tools` では、1行目に `[server] glossary: コマンドで起動（uv run python -m app.mcp_server）` と出て、その下に `glossary_search_glossary` の1個）
- STEP 2 の [tool call]：`glossary_search_glossary({'query': '3レベル'})`（`[usage] 入力 715 tokens / 出力 168 tokens / モデル応答 2 回`）
- STEP 3 の [tool call]：`fetch_fetch({'url': 'https://modelcontextprotocol.io/'})`（`[usage] 入力 2,230 tokens / 出力 119 tokens / モデル応答 2 回`）
- STEP 4 の [tool call]：
  - `aws_aws___search_documentation({'topics': ['general'], 'search_phrase': 'Amazon S3 バージョニング 概要'})`
  - `aws_aws___search_documentation({'search_phrase': 'What is versioning in Amazon S3', 'topics': ['general']})`
  - （`[usage] 入力 11,339 tokens / 出力 132 tokens / モデル応答 3 回`。aws を足すと、一覧のツールは 2 個から 7 個に増えた：`aws_aws___read_documentation`、`aws_aws___search_documentation`、`aws_aws___list_regions`、`aws_aws___get_regional_availability`、`aws_aws___retrieve_skill`）
- 気づき・疑問：
  - STEP 3 で、最初は設定ファイルの保存に失敗し、fetch がない状態で同じ質問をしてしまった。そのときモデルは URL を読まず、`glossary_search_glossary({'query': 'Model Context Protocol'})` を呼び、用語集の定義だけで「3行の要約」をそれらしく書いた。答えの文面だけでは、ページを読んだかどうかが分からない。`--trace` でツール呼び出しを見ないと気づけなかった
  - fetch は、本文を取る前に `robots.txt` を取得していた（`GET https://modelcontextprotocol.io/robots.txt`）。トップページは `/docs/2026-07-28/getting-started/intro.md` に 307 でリダイレクトされ、その Markdown を読んでいた
  - aws のツール名は `aws_aws___search_documentation` のように `aws` が2回付く。設定ファイルのサーバー名 `aws` と、サーバー側のツール名 `aws___search_documentation` がつながるため。サーバー名を短くしても、サーバー側の名前は変えられない
  - aws を足すと入力トークンが約 11,000 に増えた（STEP 2 は 715）。ツールの説明文と検索結果がそのまま入るので、外部のサーバーを足すほど1回の質問が重くなる

## 宿題

<!-- 基礎・実装・発展のどれか1つに取り組めば完了です。 -->

- 取り組んだレベル：基礎 / 実装 / 発展
- やったこと：
- 結果：
- 気づき・疑問：
