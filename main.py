from deepface import DeepFace
import numpy as np
import time
import bloom_filters as bf
import cripto_homo as ch
import json
import os
import  bioconvolution as bc
import tracemalloc

def extrair_embedding(imagem_path):
    # Extrai um vetor de características faciais (embedding) da imagem.
    # Utiliza o modelo FaceNet por meio da biblioteca DeepFace.

    embedding = DeepFace.represent(img_path=imagem_path, model_name="Facenet")[0]["embedding"]
    return np.array(embedding)

def salvar_em_json(dados, nome_arquivo):
    """
    Salva um dicionário de dados em formato JSON.

    Args:
        dados (dict): Dicionário com os dados protegidos.
        nome_arquivo (str): Nome do arquivo para salvar (ex: 'fuzzy_vault.json').
    """
    with open(nome_arquivo, 'w') as f:
        json.dump(dados, f, indent=4)

vetor_1 = extrair_embedding("Imagens/dacio1.jpg")
vetor_2 = extrair_embedding("Imagens/dacio2.jpg")
vetor_3 = extrair_embedding("Imagens/lu.jpg")
vetor_4 = extrair_embedding("Imagens/luane.jpg")
vetor_5 = extrair_embedding("Imagens/v1.jpeg")

print("--------------------------------------------")

# Bloom Filters

# tracemalloc.start()
# inicio = time.time()

# semente = 1

# bf.cadastrar_usuario("Usuario1", vetor_1, semente)
# bf.cadastrar_usuario("Usuario2", vetor_2, semente)
# bf.cadastrar_usuario("Usuario3", vetor_3, semente)
# bf.verificar_usuario(vetor_2, semente)

# tempo_bloom = time.time() - inicio
# mem_bf_atual, mem_bf_pico = tracemalloc.get_traced_memory()
# tracemalloc.stop()

# print(f"[Bloom Filter] Tempo: {tempo_bloom:.4f} segundos")
# print(f"[Bloom Filter] Memória atual: {mem_bf_atual / 1024:.2f} KB")
# print(f"[Bloom Filter] Pico de memória: {mem_bf_pico / 1024:.2f} KB")

# print("--------------------------------------------")

# # Criptografia Homomorfica

tracemalloc.start()
inicio = time.time()

ch.cadastrar_user("Usuario2", vetor_1, True)
ch.autenticacao("Usuario2", vetor_2)

tempo_ch = time.time() - inicio
mem_ch_atual, mem_ch_pico = tracemalloc.get_traced_memory()
tracemalloc.stop()

print(f"[Criptografia Homomorfica] Tempo: {tempo_ch:.4f} segundos")
print(f"[Criptografia Homomorfica] Memória atual: {mem_ch_atual / 1024:.2f} KB")
print(f"[Criptografia Homomorfica] Pico de memória: {mem_ch_pico / 1024:.2f} KB")

print("--------------------------------------------")

# Bio-Convolution

# tracemalloc.start()
# inicio = time.time()

# usuario = "Usuario2"
# pin = 1234
# # imagem_cadastro = "Imagens/v1.jpeg"
# # imagem_verificacao = "Imagens/v2.jpeg"

# bc.cadastrar_usuario_com_vetor(usuario, vetor_1, pin)
# bc.verificar_usuario_com_vetor(usuario, vetor_2, pin, limiar=30)

# tempo_bio = time.time() - inicio
# mem_bio_atual, mem_bio_pico = tracemalloc.get_traced_memory()
# tracemalloc.stop()

# print(f"[Bio-Convolution] Tempo: {tempo_bio:.4f} segundos")
# print(f"[Bio-Convolution] Memória atual: {mem_bio_atual / 1024:.2f} KB")
# print(f"[Bio-Convolution] Pico de memória: {mem_bio_pico / 1024:.2f} KB")