# Qwen4-35B-A3B ローカルチャット

## LookAtMyQuant で起動

Windows 11 x64 の PowerShell から LookAtMyQuant の CUDA ランタイムを直接起動します。前提は CUDA 13.0 に対応する NVIDIA ドライバー、`uv`、Git、[Visual C++ Redistributable x64](https://aka.ms/vs/17/release/vc_redist.x64.exe) です。初回起動時に `.runtime/lamq-win` に Python 3.11 の仮想環境を構築し、PyTorch CUDA と Triton for Windows をインストールします。選んだモデルは Hugging Face のローカルキャッシュにダウンロードされます。

| `-Model` | Hugging Face モデル | モデルのディスク容量（配布元記載） |
| --- | --- | ---: |
| `mobile`（既定） | [3.5–10.6 GB mobile split](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-3.5-10.6GB) | 約18.56 GB |
| `14.7GB` | [14.7 GB](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.7GB) | 約21.69 GB |

RTX 3060 Ti 8 GB では mobile split を選びます。既定の `stock` は配布元の評価で精度が高いルーターです。`fast` は SSD からのエキスパート読み込み量を減らします。

```powershell
# mobile split（stock）
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1

# mobile split（fast）
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -RouterMode fast

# 14.7 GB 版（配布元の推奨は VRAM 16～24 GB）
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Model 14.7GB

# mobile split で日本語の生成を確認
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Check
```

起動後は Windows のブラウザーで [ローカルチャット](http://127.0.0.1:8080/) を開きます。API のモデル ID は `GET /v1/models` で確認できます。コンテキストの上限は入出力を合わせて2,048トークンです。

## OpenVINO GenAI で起動

Windows x64 で、`openvino_genai.VLMPipeline` を使って Qwen4-35B-A3B と日本語でテキストチャットできます。起動には `uv` が必要です。初回起動時に Python 3.12 の仮想環境 `.runtime/ov-genai-env` を用意し、Qwen4 対応の OpenVINO GenAI nightly をインストールします。

### モデルの用意

OpenVINO 配布版を使う場合は、リポジトリのルートで変換済み INT4 モデル（約40.4 GB）をダウンロードします。別の OpenVINO IR は起動時に `-ModelPath` で指定できます。[OpenVINO のモデルカード](https://huggingface.co/OpenVINO/Qwen4-35B-A3B-int4-ov)

```powershell
uvx --from huggingface-hub hf download OpenVINO/Qwen4-35B-A3B-int4-ov --local-dir models/Qwen4-35B-A3B-INT4-OV
```

### 起動

既定では Intel GPU で言語モデルを実行します。N-gram 埋め込みは CPU で処理します。GPU の代わりに CPU で起動する場合は `-Device CPU` を指定します。モデルのコンパイル後に表示される [ローカルチャット](http://127.0.0.1:8080/) を開きます。終了は `Ctrl+C` です。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Model openvino

# 日本語の生成を確認
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Model openvino -Check
```

### LookAtMyQuant 14.0 GB 版を変換して使う

`-LookAtMyQuant` は [14.0 GB 版](https://huggingface.co/shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-14.0GB) のテキスト重みと N-gram テーブルを展開し、言語モデルを INT4、トークンと N-gram の埋め込みを INT8 に再量子化します。GenAI のパイプライン初期化に必要な画像エンコーダーは OpenVINO 配布版のコンポーネントを使います。このデモはテキストチャット用です。既定の保存先に変換したモデルがあると、`-Model openvino` で選ばれます。

変換には Git と `uv` を使用します。ダウンロード、展開、再量子化には空き容量約400 GB が目安です。途中で止まった場合は同じコマンドで完了済みの展開シャードを再利用できます。展開済みの BF16 チェックポイントは `models/Qwen4-35B-A3B-LookAtMyQuant-14.0GB-unpacked` に保存されます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\prepare-openvino.ps1 -LookAtMyQuant
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Model openvino -Device GPU -Check
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Model openvino -Device GPU
```

### 元チェックポイントから変換する場合

Windows x64、Python 3.12、`uv`、対応するIntel GPUを使用します。初回は約114 GBのチェックポイントと変換用の一時ファイルが必要です。空きディスク容量は約370 GBを目安にしてください。ダウンロード済みのチェックポイントは `-SourcePath` で指定できます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\prepare-openvino.ps1
```

### チャットAPI

サーバー起動後、別の PowerShell で実行できます。コンテキスト長は2,048トークンです。

```powershell
$body = @{
    model = 'Qwen4-35B-A3B-INT4-OV'
    messages = @(@{ role = 'user'; content = '日本の首都を一言で答えてください。' })
    max_tokens = 32
} | ConvertTo-Json -Depth 4

$reply = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' `
    -Method Post -ContentType 'application/json; charset=utf-8' `
    -Body ([Text.Encoding]::UTF8.GetBytes($body))
$reply.choices[0].message.content
```
