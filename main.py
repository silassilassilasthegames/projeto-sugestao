import random
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# =========================
# DADOS DE TREINO
# =========================

frases = [
    "quero assistir um filme",
    "me indica um filme",
    "o que ver hoje",
    
    "o que comer hoje",
    "me sugere comida",
    "ideia de jantar",
    
    "o que estudar",
    "me sugere um estudo",
    "o que aprender hoje",
    
    "quero abrir um negócio",
    "ideia de negócio",
    "como ganhar dinheiro"
]

categorias = [
    "filme", "filme", "filme",
    "comida", "comida", "comida",
    "estudo", "estudo", "estudo",
    "negocio", "negocio", "negocio"
]

# =========================
# TREINAMENTO DO MODELO
# =========================

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(frases)

modelo = MultinomialNB()
modelo.fit(X, categorias)

# =========================
# BASE DE SUGESTÕES
# =========================

sugestoes = {
    "filme": ["Interestelar", "Matrix", "Inception"],
    "comida": ["Pizza", "Lasanha", "Strogonoff"],
    "estudo": ["Python", "Inteligência Artificial", "Banco de Dados"],
    "negocio": ["Loja online", "Canal no YouTube", "Dropshipping"]
}

# =========================
# FUNÇÃO DE RESPOSTA
# =========================

def sugerir(texto):
    texto_vetorizado = vectorizer.transform([texto])
    categoria = modelo.predict(texto_vetorizado)[0]
    
    resposta = random.choice(sugestoes[categoria])
    
    return categoria, resposta

# =========================
# LOOP PRINCIPAL
# =========================

print("🤖 Sistema de Sugestão Inteligente (digite 'sair' para encerrar)\n")

while True:
    entrada = input("Você: ")
    
    if entrada.lower() == "sair":
        break
    
    categoria, resposta = sugerir(entrada)
    
    print(f"IA ({categoria}): {resposta}\n")