import os
from dotenv import load_dotenv
from langchain_postgres import PGVector
from providers import get_collection_name, get_embeddings

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def initStore():
  load_dotenv()
  database_url = os.getenv("DATABASE_URL")
  collection_name = get_collection_name()
  
  store = None
  embeddings = get_embeddings()
  
  try:
      store = PGVector(
          embeddings=embeddings,
          collection_name=collection_name,
          connection=database_url,
          use_jsonb=True,
      )
      return store
  except Exception as e:
      print(f" Erro ao conectar ao banco vetorial: {e}")
      raise e

def search_prompt(question):
  store = initStore()
  if not store:
    raise Exception("Banco vetorial não inicializado")
  try:
    busca = store.similarity_search_with_score(question, k=10)
    
    docs = []
    for document, score in busca:
        docs.append({
            'content': document.page_content, 
            'metadata': document.metadata,    
            'score': score                    
        })
    
    if not docs:
      return "Não tenho informações necessárias para responder sua pergunta."
        
    context = "\n\n".join([doc['content'] for doc in docs])
    
    full_prompt = PROMPT_TEMPLATE.format(
        contexto=context,
        pergunta=question
    )
    
    return full_prompt
  except Exception as e:
        print(f" Erro ao buscar: {e}")
        return "Erro"