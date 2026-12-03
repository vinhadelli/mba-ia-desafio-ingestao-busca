from search import search_prompt
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from providers import get_chat_model, get_provider

def buscarResposta(pergunta):
    prompt = search_prompt(pergunta)
    llm = get_chat_model()
    chain = llm | StrOutputParser()
    return chain.invoke(prompt)

def main():
    load_dotenv()
    print(f"Provedor ativo (chat): {get_provider('CHAT_PROVIDER')}")
    print("Digite sua pergunta (ou 'sair' para encerrar).")
    while True:
        try:
            pergunta = input("\nPERGUNTA: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaindo...")
            break

        if pergunta.lower() in {"sair", "exit", ":q"}:
            print("Saindo...")
            break

        resp = buscarResposta(pergunta)
        print(f"RESPOSTA: {resp}")
    
    pass

if __name__ == "__main__":
    main()