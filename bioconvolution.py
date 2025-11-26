
import os
import numpy as np
import hashlib
import cv2
import tensorflow as tf
import logging
from deepface.commons import functions
from deepface.basemodels import Facenet
from deepface.commons import distance as dst

# Desativa warnings do TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
tf.get_logger().setLevel(logging.ERROR)

# Diretório para armazenar templates
DIRETORIO = "Banco_de_dados"
os.makedirs(DIRETORIO, exist_ok=True)

# Função para carregar modelo
def build_facenet_model():
    return Facenet.loadModel()

# Extração de embeddings faciais com DeepFace + Facenet
def extrair_embedding(img_path):
    model = build_facenet_model()
    target_size = functions.find_target_size(model_name="Facenet")

    img_objs = functions.extract_faces(
        img=img_path,
        target_size=target_size,
        detector_backend="opencv",
        grayscale=False,
        enforce_detection=True,
        align=True,
    )

    for img, _, _ in img_objs:
        img = functions.normalize_input(img=img, normalization="base")
        embedding = model.predict(img, verbose=0)[0].tolist()
        return np.array(embedding)

# Vetor H aleatório com semente
def gerar_vetor_h(tamanho, pin):
    np.random.seed(int(pin))
    return np.random.random(tamanho)

# Gera template revogável (embedding convoluído com vetor H)
def extrair_template_revogavel(imagem_path, pin):
    embedding = extrair_embedding(imagem_path)
    print(embedding)
    h = gerar_vetor_h(len(embedding), pin)
    template_revogavel = np.convolve(h, embedding)
    return template_revogavel

# Hash do nome
def hash_nome(nome):
    return hashlib.sha256(nome.encode()).hexdigest()

# Salva template em .txt
def salvar_template(nome, template):
    nome_arquivo = os.path.join(DIRETORIO, hash_nome(nome) + ".txt")
    with open(nome_arquivo, "w") as f:
        for valor in template:
            f.write(f"{valor}\n")
    # print(f"Template salvo para {nome} em {nome_arquivo}")

# Carrega template do disco
def carregar_template(nome):
    nome_arquivo = os.path.join(DIRETORIO, hash_nome(nome) + ".txt")
    with open(nome_arquivo, "r") as f:
        return np.array([float(linha.strip()) for linha in f.readlines()])

def cadastrar_usuario_com_vetor(nome, vetor, pin):
    h = gerar_vetor_h(len(vetor), pin)
    # print(h)
    template = np.convolve(h, vetor)
    # print("Resultado Modelo Convolvido(Cadastro):")
    # print(template)
    salvar_template(nome, template)

# Verificação com vetor
def verificar_usuario_com_vetor(nome, vetor, pin, limiar=15.0):
    caminho = os.path.join(DIRETORIO, hash_nome(nome) + ".txt")
    if not os.path.exists(caminho):
        print("❌ Usuário não encontrado.")
        return False
    template_salvo = carregar_template(nome)
    # print("Modelo recuperado BD:")
    # print(template_salvo)
    h = gerar_vetor_h(len(vetor), pin)
    template_teste = np.convolve(h, vetor)
    distancia = dst.findEuclideanDistance(template_salvo, template_teste)
    # print("Distancia entre Modelos:")
    # print(distancia)
    print(f"Distância para {nome}: {distancia:.4f}")
    if distancia <= limiar:
        print(f"✅ Usuário reconhecido: {nome}")
        return True
    else:
        print("❌ Usuário não reconhecido.")
        return False
