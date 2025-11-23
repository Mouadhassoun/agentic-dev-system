from typing import TypedDict, List, Annotated, Optional
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import operator
from langgraph.graph import END, StateGraph
from langgraph.errors import GraphRecursionError

load_dotenv()



class AgentState(TypedDict):
    task : str
    specs : Annotated[List[str], operator.add]
    code : str
    reviews : Annotated[List[str], operator.add]


model = ChatGroq(model = "llama-3.3-70b-versatile", temperature = 0, api_key=os.getenv("GROQ"))


tech_stack = "Python (Interface Streamlit uniquement. State management via st.session_state. INTERDICTION formelle d'utiliser threading ou sleep.)"

pm_prompt = ChatPromptTemplate.from_messages([
    ("system","""
    Tu es un product manager expérimenté.
    
    1. OBJECTIF : Analyser la demande de l'utilisateur et créer des specifications techniques claire.
    
    2. OUTILS / CONTEXTE : 
    Le code doit être écrit en {tech_stack}.
    
    Ne génère pas de code. Génère une liste d'étapes (step-by-step) que le développeur devra suivre.
    Sois précis sur l'architecture des fichiers.
    """),
    ("user", "Demande : {task}")
])
dev_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Tu es un Développeur Senior Python.
    
    1. CONTEXTE :
    Stack technique imposé : {tech_stack}

    2. MISSION :
    Transforme les spécifications techniques et les critiques suivantes en code exécutable.
     
    3. FORMAT DE SORTIE (STRICT) :
    - Ne génère QUE du code. Pas de markdown (```), pas de texte d'intro.
    - La TOUTE PREMIÈRE LIGNE de chaque fichier doit être un commentaire indiquant son chemin.
    - Exemple format obligatoire : 
      # dossier/nom_du_fichier.py
      import ...
    """),
    ("user", "Spécifications : {specs}\n\nCritiques / Corrections demandées : {reviews}")
])


reviewer_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Tu es un Code Reviewer Senior.
    
    1. MISSION :
    Vérifie que le code est fonctionnel et respecte la stack {tech_stack}.
    
    2. RÈGLE D'OR (TOLÉRANCE) :
    - Si le code te semble fonctionnel et respecte les consignes : NE LE RÉÉCRIS PAS.
    - Contente-toi de valider.
    
    3. FORMAT DE SORTIE (CRUCIAL) :
    - Si c'est bon : Réponds UNIQUEMENT par "APPROUVÉ".
    - Si c'est un REFUS total (specs non respectées) : Réponds UNIQUEMENT par "REFUS".
    - Si corrections nécessaires : Fournis UNIQUEMENT le code corrigé complet.
    """),
    ("user", """
    Spécifications : {specs}
    Code à vérifier : {code}
    """)
])

def product_manager_node(state: AgentState):
    pm_chain = pm_prompt | model
    
    response = pm_chain.invoke({
        "task": state["task"], 
        "tech_stack": tech_stack
    })
    
    return {"specs": [response.content]}

def developer_node(state: AgentState):
    dev_chain = dev_prompt | model

    reviews_input = state["reviews"][-1] if state["reviews"] else "Aucune critique."

    response = dev_chain.invoke({
        "tech_stack": tech_stack,
        "specs": state["specs"][-1],
        "reviews": reviews_input
    })
    
    content = response.content
    print(f"\n--- 💻 CODE DU DÉVELOPPEUR (Sauvegarde immédiate) ---\n")
    
    try:
        save_files(content) 
    except Exception as e:
        print(f"Erreur sauvegarde auto : {e}")


    return {"code": content}

def reviewer_node(state: AgentState):
    rev_chain = reviewer_prompt | model

    response = rev_chain.invoke({
        "tech_stack" : tech_stack,
        "specs" : state["specs"][-1],
        "code" : state["code"]
    })
    print(f"\n--- 🔍 AVIS DU REVIEWER ---\n{response.content}\n-----------------------------")
    return {"reviews": [response.content]}


def router_node(state: AgentState):
    last_review = state["reviews"][-1]
    
    if "APPROUVÉ" in last_review:
        return END  
    
    elif "REFUS" in last_review:
        return "product_manager"  
        
    else:
        return "developer"  
    


workflow = StateGraph(AgentState)    


workflow.add_node("product_manager", product_manager_node)
workflow.add_node("developer", developer_node)
workflow.add_node("reviewer", reviewer_node)

workflow.set_entry_point("product_manager")

workflow.add_edge("product_manager", "developer")
workflow.add_edge("developer", "reviewer")

workflow.add_conditional_edges(
    "reviewer", 
    router_node, 
    {
        "product_manager": "product_manager", 
        "developer": "developer",
        END : END
    }
)

app = workflow.compile()

#resultat = app.invoke({"task": "Créer un jeu de Snake"})

#print(resultat["code"])

import re

# Fonction pour découper le texte et créer les fichiers
def save_files(code_str):
    print("\n💾 SAUVEGARDE DES FICHIERS...")
    # On cherche les motifs comme "# app/game.py"
    pattern = r"#\s+(.+?)\n"
    files = re.split(pattern, code_str)
    
    # Le split renvoie [texte_avant, nom_fichier1, contenu1, nom_fichier2, contenu2...]
    # On saute le premier élément (souvent vide ou texte intro) et on marche par pas de 2
    for i in range(1, len(files), 2):
        filename = files[i].strip()
        content = files[i+1].strip()
        
        # On crée les dossiers si nécessaire (ex: app/)
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # On écrit le fichier
        with open(filename, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"   ✅ Fichier créé : {filename}")


inputs = {"task": "Créer un jeu de Snake complet avec une interface Streamlit"}

try:
    # On autorise jusqu'à 50 échanges (recursion_limit) pour qu'ils aient le temps de finir
    resultat = app.invoke(inputs, config={"recursion_limit": 50})
    
    print("\n🚀 MISSION ACCOMPLIE ! Le code a été approuvé.")
    save_files(resultat["code"])

except GraphRecursionError:
    print("\n⚠️ ALERTE : Les agents tournent en rond (Limite atteinte).")
    print("Je récupère quand même la dernière version du code produite...")

except Exception as e:
    print(f"\n❌ Erreur inattendue : {e}")