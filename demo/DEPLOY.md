# Hosting the demo

The live demo at https://urdu.deeznust.com is `demo/app.py` running on a small CPU server
(4 vCPU, 8 GB RAM). The model is 0.5B parameters, so a reply takes a few seconds without a GPU.

## Run it anywhere

```bash
pip install -r requirements.txt gradio
python demo/app.py                 # http://127.0.0.1:7860
```

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `ZaynIkhlaq/qwen2.5-0.5b-urdu-english` | Hugging Face repo or local folder with the merged model |
| `TORCH_THREADS` | all cores | CPU threads used for generation |
| `GRADIO_SERVER_NAME` / `GRADIO_SERVER_PORT` | `127.0.0.1` / `7860` | Where Gradio listens |

One request is generated at a time; up to 16 wait in a queue.

## How the live copy is set up

1. **systemd** keeps the app running (`/etc/systemd/system/urdu-assistant.service`):

   ```ini
   [Service]
   User=dodo
   WorkingDirectory=/path/to/llm-project
   Environment=GRADIO_SERVER_NAME=127.0.0.1 GRADIO_SERVER_PORT=7869
   Environment=GRADIO_ANALYTICS_ENABLED=False TORCH_THREADS=3
   Environment=MODEL=ZaynIkhlaq/qwen2.5-0.5b-urdu-english
   ExecStart=/path/to/llm-project/.venv/bin/python demo/app.py
   Restart=on-failure
   Nice=10
   MemoryMax=3500M

   [Install]
   WantedBy=multi-user.target
   ```

2. **nginx** terminates TLS (Let's Encrypt via Certbot) and proxies to the app. The parts that
   matter for Gradio: WebSocket/streaming headers, no response buffering, a long read timeout,
   and a rate limit loose enough for the page's many asset requests.

   ```nginx
   limit_req_zone $binary_remote_addr zone=urdu_all:10m rate=60r/s;

   server {
       server_name urdu.deeznust.com;
       location / {
           limit_req zone=urdu_all burst=300 nodelay;
           proxy_pass http://127.0.0.1:7869;
           proxy_http_version 1.1;
           proxy_set_header Host $host;
           proxy_set_header Upgrade $http_upgrade;
           proxy_set_header Connection "upgrade";
           proxy_set_header X-Forwarded-Proto $scheme;
           proxy_buffering off;
           proxy_read_timeout 300s;
       }
   }
   ```

3. **DNS**: an A record for the subdomain pointing at the server.

After changing the app: `sudo systemctl restart urdu-assistant`. Logs: `journalctl -u urdu-assistant`.

Hugging Face Spaces would also run `demo/app.py` unchanged, but free CPU Gradio Spaces were
not available to our account, so we host it ourselves.
