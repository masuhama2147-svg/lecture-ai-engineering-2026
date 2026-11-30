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

- 取り組んだレベル：基礎
- やったこと：
  - `app/mcp_server.py` の `TODO(宿題・基礎)` の下に `server.tool()(tools.get_lecture_summary)` の1行を書き足した。エージェント側（`app/mcp_servers.json`・`app/mcp_agent.py`）は変えていない
  - 演習を commit したあとに `git status` を実行し、変更が `app/mcp_server.py` だけであることを確かめた（` M app/mcp_server.py` の1行）
  - `--list-tools`、`--trace "第2回では何を学びますか？"`、`uv run pytest -q` を実行した。比較のため、書き足す前にも同じ質問を一度流した（演習の fetch・aws は設定に残したまま）
- 結果：
  - `--list-tools`：ツールが 7 個から 8 個に増え、`glossary_search_glossary` の次に `glossary_get_lecture_summary` が並んだ。説明文は `指定した回（1始まりの整数）の講義の要点を返す。` で、引数は `{"lecture": {"title": "Lecture", "type": "integer"}}`。`app/tools.py` の docstring と型ヒントが、そのまま説明文と引数になっている
  - `--trace`（書き足したあと）：`[tool call]   glossary_get_lecture_summary({'lecture': 2})`。`[tool return]` は `# 第2回 ファインチューニングとLoRA` から始まる要点で、答えは「事前学習とファインチューニングの違い」「SFT」「PEFT と LoRA」「QLoRA と過学習への注意」「Colab での LoRA 学習の演習」を挙げた（`[usage] 入力 5,942 tokens / 出力 209 tokens / モデル応答 2 回`）
  - `--trace`（書き足す前）：`[tool call]   glossary_search_glossary({'query': '第2回'})`。用語集から第2回の用語（LoRA など）を拾い、「LoRA・QLoRA などの PEFT を学ぶ」と答えた。間違いではないが、事前学習との違いや SFT には触れず、用語の寄せ集めになっていた（`入力 5,487 tokens / 出力 185 tokens / モデル応答 2 回`）
  - `uv run pytest -q`：`21 passed`（書き足す前も `21 passed`）
- 気づき・疑問：
  - エージェントのコードも設定も変えずに、サーバーに1行足しただけで、モデルが新しいツールを選んで使った。エージェントは起動のたびにサーバーへツールの一覧を問い合わせるので、ツールを増やす作業がサーバー側だけで済む
  - ツールがないとき、モデルは手元のツール（用語集の検索）で何とか答えを作り、答えはそれらしく見えた。どちらが正しいツールかは、答えの文面ではなく `[tool call]` で見分ける必要がある（演習の STEP 3 と同じ気づき）
  - テストは書き足す前も後も `21 passed` だった。`tests/test_mcp_server.py` は `search_glossary` が一覧に「含まれる」ことだけを確かめていて（宿題でツールを足しても壊れないようにするため）、`get_lecture_summary` が公開されたかは確かめていない。宿題ができたかどうかは、テストではなく `--list-tools` と `--trace` で確かめた
  - 疑問：ツールが増えるほど、モデルがどれを選ぶかは説明文しだいになる。今回は `get_lecture_summary` の説明文に「「第3回では何を学ぶ？」のように…聞かれたときに使う」と書いてあるので選ばれたと考えられる。似た説明文のツールが複数のサーバーにあると、どちらが選ばれるのか
