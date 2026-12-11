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

## OpenVINO INT4 で起動

Windows上のブラウザーで、Qwen4-35B-A3Bと日本語でテキストチャットできます。Qwenの元チェックポイントからOpenVINO IRを生成し、言語モデルの重みをNNCFでINT4に圧縮します。TransformerはOpenVINOのIntel GPUプラグイン、N-gram埋め込みはOpenVINOのCPUプラグインで実行します。Optimum IntelのQwen4エクスポーターは埋め込み表にINT8を使用します。

[Qwenのモデルカード](https://huggingface.co/Qwen/Qwen4-35B-A3B) · [Optimum IntelのQwen4対応](https://github.com/huggingface/optimum-intel/pull/2173)

### 起動

変換済みモデル本体は約40.4 GBで、`models/Qwen4-35B-A3B-INT4-OV` にあります。以下を実行し、[ローカルチャット](http://127.0.0.1:8080/) を開きます。最初の応答ではGPUのコンパイルに時間がかかります。終了は `Ctrl+C` です。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Model openvino
```

### 変換

Windows x64、Python 3.12、`uv`、対応するIntel GPUを使用します。初回は約114 GBのチェックポイントと変換用の一時ファイルが必要です。空きディスク容量は約370 GBを目安にしてください。ダウンロード済みのチェックポイントは `-SourcePath` で指定できます。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\prepare-openvino.ps1
```

変換後、GPUとINT4モデルの生成を日本語の質問で確認します。

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run-demo.ps1 -Model openvino -Check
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
