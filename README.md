# Ingestão e Busca Semântica com LangChain, Postgres (pgVector) e Ollama / OpenAI / Google

## Objetivo

Software em Python com LangChain para:

- **Ingestão**: ler um arquivo PDF, dividir em chunks e salvar os vetores em um banco PostgreSQL com extensão `pgVector`.
- **Busca e Chat (CLI)**: permitir perguntas via terminal e responder utilizando **apenas** o conteúdo recuperado do PDF.

O projeto suporta seleção dinâmica do provedor via `.env` entre **OpenAI**, **Google (Gemini)** e **Ollama** (execução local).

---

## Pré-requisitos

- **Python 3.11+**
- **Docker e Docker Compose** (para o PostgreSQL com `pgVector`)
- **Chave de API** (se usar `openai` ou `google`) ou **Ollama instalado e em execução** (se usar `ollama`)

---

## Estrutura do projeto

```text
├── docker-compose.yml    # PostgreSQL 17 + extensão pgvector
├── requirements.txt      # Dependências Python
├── .env.example          # Template das variáveis de ambiente
├── src/
│   ├── providers.py      # Fábrica de embeddings e modelos de chat (openai | google | ollama)
│   ├── ingest.py         # Script de ingestão do PDF no pgVector
│   ├── search.py         # Busca vetorial (k=10) e montagem do prompt
│   └── chat.py           # CLI interativo para perguntas e respostas
├── document.pdf          # PDF padrão para ingestão
└── README.md             # Instruções de execução
```

---

## Configuração (`.env`)

1. Copie o template de variáveis de ambiente:

   **Windows (PowerShell):**
   ```powershell
   Copy-Item .env.example .env
   ```

   **Linux / macOS:**
   ```bash
   cp .env.example .env
   ```

2. Edite o `.env` e escolha o provedor em `LLM_PROVIDER`:

   - `openai` — usa `OPENAI_API_KEY`, `OPENAI_EMBEDDING_MODEL` e `OPENAI_CHAT_MODEL`
   - `google` — usa `GOOGLE_API_KEY`, `GOOGLE_EMBEDDING_MODEL` e `GOOGLE_CHAT_MODEL`
   - `ollama` — usa `OLLAMA_BASE_URL`, `OLLAMA_EMBEDDING_MODEL` e `OLLAMA_CHAT_MODEL`

   Caso queira usar provedores diferentes para embeddings e chat, descomente e defina `EMBEDDING_PROVIDER` e `CHAT_PROVIDER` no `.env`.

   > **Nota sobre GPU no Ollama**: se ocorrer erro de CUDA/driver ao rodar o Ollama localmente (ex.: `CUDA error: the provided PTX was compiled with an unsupported toolchain`), mantenha `OLLAMA_NUM_GPU=0` no `.env` para forçar a execução em CPU.

   > **Atenção sobre dimensões no pgVector**: modelos de embedding diferentes geram vetores com dimensões diferentes. Se você trocar de provedor ou modelo de embedding após uma ingestão, altere `PG_VECTOR_COLLECTION_NAME` no `.env` (ou recrie o banco/volume do Docker) antes de rodar a ingestão novamente.

---

## Como executar

### 1. Subir o banco de dados

```bash
docker compose up -d
```

Isso iniciará o container `postgres_rag` na porta `5438` e criará a extensão `vector` no banco `rag`.

### 2. Criar o ambiente virtual e instalar as dependências

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. (Apenas se usar Ollama) Baixar os modelos locais

Garanta que o serviço do Ollama esteja rodando e baixe os modelos configurados no `.env` (por padrão no `.env.example`, `bge-m3` para embeddings e `mistral:latest` para chat):

```bash
ollama pull bge-m3
ollama pull mistral:latest
```

### 4. Executar a ingestão do PDF

```bash
python src/ingest.py
```

O script lerá o arquivo definido em `PDF_PATH` (`document.pdf`), dividirá em chunks de `1000` caracteres com overlap de `150`, gerará os embeddings usando o provedor configurado e salvará na coleção `PG_VECTOR_COLLECTION_NAME`.

### 5. Rodar o chat no terminal

```bash
python src/chat.py
```

Digite sua pergunta no terminal (ou `sair` para encerrar).