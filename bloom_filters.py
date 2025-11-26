import numpy as np
from deepface import DeepFace
from pybloom_live import BloomFilter
import hashlib
import os
import json

# Parâmetros globais
BLOOM_CAPACITY = 150
BLOOM_ERROR_RATE = 0.001
DIRETORIO_DADOS = "usuarios_bloom"

os.makedirs(DIRETORIO_DADOS, exist_ok=True)

def extrair_embedding(imagem_path):
    embedding = DeepFace.represent(img_path=imagem_path, model_name="Facenet")[0]["embedding"]
    return np.array(embedding)

def binarizar_vetor(vetor):
    media = np.mean(vetor)
    return np.where(vetor > media, 1, 0)

def vetor_para_itens_bloom(vetor_binario, semente):
    itens = []
    for i, bit in enumerate(vetor_binario):
        item = hashlib.sha256(f"{i}:{bit}{semente}".encode()).hexdigest()
        itens.append(item)
    return itens

def salvar_em_json(nome, itens):
    dados = {
        "nome": nome,
        "itens": itens
    }
    caminho = os.path.join(DIRETORIO_DADOS, f"{nome}.json")
    with open(caminho, 'w') as f:
        json.dump(dados, f, indent=4)

def carregar_usuarios():
    banco = {}
    for arquivo in os.listdir(DIRETORIO_DADOS):
        if arquivo.endswith(".json"):
            caminho = os.path.join(DIRETORIO_DADOS, arquivo)
            with open(caminho, "r") as f:
                dados = json.load(f)
                nome = dados["nome"]
                itens = dados["itens"]
                bf = BloomFilter(capacity=BLOOM_CAPACITY, error_rate=BLOOM_ERROR_RATE)
                for item in itens:
                    bf.add(item)
                banco[nome] = (bf, itens)
    return banco

def comparar_bloom(itens_consulta, bf_cadastrado):
    interseccao = sum(1 for item in itens_consulta if item in bf_cadastrado)
    total = len(itens_consulta) + BLOOM_CAPACITY
    return 1 - (2 * interseccao / total)

# ---------- FUNÇÕES PÚBLICAS ----------

def cadastrar_usuario(nome, emb, semente):
    np.array(emb)
    # print("Vetor de caracterisitcas(Cadastro):")
    # print(emb)
    vetor_bin = binarizar_vetor(emb)
    # print("Resultado Binarização(Cadastro):")
    # print(vetor_bin)
    itens = vetor_para_itens_bloom(vetor_bin, semente)
    # print("Filtro Bloom (Cadastro):")
    # print(itens)
    salvar_em_json(nome, itens)
    # print(f"Usuário '{nome}' cadastrado com sucesso!")

def verificar_usuario(emb, semente, limiar=0.4):
    np.array(emb)
    # print("Vetor de caracterisitcas(Autenticação):")
    # print(emb)
    vetor_bin = binarizar_vetor(emb)
    # print("Resultado Binarização(Autenticação):")
    # print(vetor_bin)
    itens_consulta = vetor_para_itens_bloom(vetor_bin, semente)
    # print("Filtro Bloom (Autenticação):")
    # print(itens_consulta)

    banco = carregar_usuarios()

    melhor_nome = None
    menor_distancia = 1.0

    for nome, (bf, _) in banco.items():
        dist = comparar_bloom(itens_consulta, bf)
        # print(f"Distância para {nome}: {(dist * 100):.4f}")
        if dist < menor_distancia:
            menor_distancia = dist
            melhor_nome = nome

    if menor_distancia <= limiar:
        print(f"✅ Usuário identificado: {melhor_nome} (distância {(menor_distancia * 100):.4f})")
        return melhor_nome
    else:
        print("❌ Usuário não identificado.")
        return None

# # ---------- TESTES ----------

# if __name__ == "__main__":
#     cadastrar_usuario("luane", "Imagens/luane.jpg")
#     cadastrar_usuario("dacio", "Imagens/vinicius.jpg")

#     verificar_usuario("Imagens/v1.jpeg", emb, limiar=0.35)
#     verificar_usuario("Imagens/v2.jpeg", limiar=0.35)
#     verificar_usuario("Imagens/luane.jpg", limiar=0.35)
