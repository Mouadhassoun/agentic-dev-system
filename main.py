import streamlit as st
import os
import re
import operator
from typing import TypedDict, List, Annotated
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph
from langgraph.errors import GraphRecursionError

# --- CONFIGURATION INITIALE ---
st.set_page_config(page_title="IA Software Factory", page_icon="🤖", layout="wide")
load_dotenv()

# --- GESTION DU DOSSIER DE SORTIE (Chemins Absolus) ---
# On définit un dossier "generated_project" à la racine de l'endroit où tourne le script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "generated_project")

def save_files(code_str):
    """Découpe le code et sauvegarde les fichiers proprement"""
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # Regex pour trouver les fichiers (# dossier/fichier.py)
    pattern = r"#\s+([a-zA-Z0-9_/.]+\.py)" 
    parts = re.split(pattern, code_str)
    
    saved_files = []
    
    # Le split renvoie [texte_intro, nom_fichier1, contenu1, nom_fichier2, contenu2...]
    # On itère à partir de l'index 1 par pas de 2
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            filename = parts[i].strip()
            content = parts[i+1].strip()
            
            # Construction du chemin complet
            full_path = os.path.join(OUTPUT_DIR, filename)
            
            # Création des sous-dossiers si nécessaire
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            
            with open(full_path, "w", encoding="utf-8") as f:
                f.write(content)
            
            saved_files.append(filename)
            
    return saved_files

# --- DÉFINITION DE L'ÉTAT ---
class AgentState(TypedDict):
    task: str
    tech_stack: str  # Ajouté dynamiquement via l'interface
    specs: Annotated[List[str], operator.add]
    code: str
    reviews: Annotated[List[str], operator.add]

# --- MODÈLE ---
api_key = os.getenv("GROQ")
if not api_key:
    st.error("❌ Clé API GROQ introuvable. Vérifiez votre fichier .env")
    st.stop()

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=api_key)

# --- PROMPTS ---
pm_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Tu es un Product Manager expert.
    OBJECTIF : Créer des specs techniques claires.
    OUTILS : Le code doit être écrit en {tech_stack}.
    
    CONSIGNE ARCHITECTURE :
    - Prévois une structure modulaire (ex: main.py, game.py, settings.py).
    - N'oublie pas de lister les fichiers nécessaires.
    
    SORTIE : Liste d'étapes (step-by-step) et architecture des fichiers. PAS DE CODE.
    """),
    ("user", "Demande : {task}")
])

dev_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Tu es un Développeur Senior.
    CONTEXTE : Stack imposée : {tech_stack}.
    
    FORMAT STRICT :
    - QUE du code. Pas de markdown, pas d'intro.
    - PREMIÈRE LIGNE OBLIGATOIRE de chaque fichier : # chemin/vers/fichier.py
    - Tu DOIS générer un fichier 'requirements.txt' à la racine.
    
    ATTENTION AUX IMPORTS :
    - Si tu définis des constantes (ex: TAILLE_ECRAN) dans un fichier (ex: settings.py), tu DOIS les importer dans les autres fichiers qui les utilisent.
    - Vérifie que chaque variable utilisée est bien définie ou importée.
    """),
    ("user", "Spécifications : {specs}\n\nCritiques : {reviews}")
])

reviewer_prompt = ChatPromptTemplate.from_messages([
    ("system", """
    Tu es un Code Reviewer Senior.
    MISSION : Vérifie que le code respecte la stack {tech_stack}.
    
    CHECKLIST DE SÉCURITÉ :
    1. IMPORTS : Vérifie que toutes les variables globales (ex: couleurs, tailles) utilisées dans un fichier sont bien importées depuis leur fichier d'origine. Chasse les "NameError".
    2. INSTALLATION : Vérifie la présence du fichier 'requirements.txt'.
    
    TOLÉRANCE : Si c'est fonctionnel, NE RÉÉCRIS PAS. Valide.
    
    FORMAT SORTIE :
    - "APPROUVÉ" si tout est bon.
    - "REFUS" si les specs sont violées.
    - Sinon, le code corrigé complet (ajoute les imports manquants).
    """),
    ("user", "Specs : {specs}\nCode : {code}")
])

# --- NOEUDS (NODES) AVEC AFFICHAGE STREAMLIT ---

def product_manager_node(state: AgentState):
    with st.chat_message("user", avatar="👩‍💼"):
        st.write("**Product Manager :** J'analyse la demande...")
        pm_chain = pm_prompt | model
        response = pm_chain.invoke({
            "task": state["task"], 
            "tech_stack": state["tech_stack"]
        })
        st.markdown(response.content) # Affiche les specs
    return {"specs": [response.content]}

def developer_node(state: AgentState):
    with st.chat_message("assistant", avatar="👨‍💻"):
        st.write("**Développeur :** Je code la solution...")
        dev_chain = dev_prompt | model
        reviews_input = state["reviews"][-1] if state["reviews"] else "Aucune critique."
        
        response = dev_chain.invoke({
            "tech_stack": state["tech_stack"],
            "specs": state["specs"][-1],
            "reviews": reviews_input
        })
        
        # Tentative de sauvegarde intermédiaire
        try:
            files = save_files(response.content)
            if files:
                st.success(f"💾 Fichiers générés : {', '.join(files)}")
        except Exception as e:
            st.warning(f"Erreur sauvegarde : {e}")
            
    return {"code": response.content}

def reviewer_node(state: AgentState):
    with st.chat_message("assistant", avatar="🧐"):
        st.write("**Reviewer :** Je vérifie le code...")
        rev_chain = reviewer_prompt | model
        response = rev_chain.invoke({
            "tech_stack": state["tech_stack"],
            "specs": state["specs"][-1],
            "code": state["code"]
        })
        
        if "APPROUVÉ" in response.content:
            st.success("✅ Code Approuvé !")
        else:
            st.warning("⚠️ Corrections demandées...")
            
    return {"reviews": [response.content]}

def router_node(state: AgentState):
    last_review = state["reviews"][-1]
    if "APPROUVÉ" in last_review:
        return END  
    elif "REFUS" in last_review:
        return "product_manager"  
    else:
        return "developer"

# --- CONSTRUCTION DU GRAPHE ---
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
        END: END
    }
)

app = workflow.compile()

# --- INTERFACE UTILISATEUR (STREAMLIT UI) ---

st.title("🏭 IA Software Factory")
st.markdown("---")

# Sidebar pour la configuration
with st.sidebar:
    st.header("🛠️ Configuration")
    
    # Choix du Tech Stack
    tech_choice = st.radio(
        "Choisissez la stack technique :",
        ["Pygame (Desktop Game)", "Streamlit (Web App)", "Custom"]
    )
    
    if tech_choice == "Pygame (Desktop Game)":
        selected_stack = "Python (Utilisant la librairie 'pygame'. Le jeu doit s'ouvrir dans une fenêtre native. INTERDICTION d'utiliser Streamlit.)"
    elif tech_choice == "Streamlit (Web App)":
        selected_stack = "Python (Interface Streamlit uniquement. State management via st.session_state. INTERDICTION d'utiliser threading ou sleep.)"
    else:
        selected_stack = st.text_area("Définissez votre stack :", "Python, Flask, ...")
        
    st.info(f"📍 Dossier de sortie :\n`{OUTPUT_DIR}`")

# Zone principale
user_task = st.text_input("Que voulez-vous construire aujourd'hui ?", placeholder="Ex: Un jeu de Snake, Un dashboard finance...")

if st.button("🚀 Lancer le développement"):
    if not user_task:
        st.warning("Veuillez entrer une tâche.")
    else:
        # Conteneur pour afficher l'historique proprement
        history_container = st.container()
        
        with history_container:
            inputs = {
                "task": user_task,
                "tech_stack": selected_stack
            }
            
            try:
                # On lance le graphe
                # Note: Dans Streamlit, comme on utilise st.chat_message DANS les nodes,
                # l'affichage se fera en temps réel pendant l'exécution de invoke()
                resultat = app.invoke(inputs, config={"recursion_limit": 50})
                
                st.balloons()
                st.success("🎉 Développement terminé avec succès !")
                
                st.markdown(f"""
                ### 📂 Votre projet est prêt !
                Vous pouvez trouver les fichiers dans le dossier suivant sur votre disque :
                
                **`{OUTPUT_DIR}`**
                
                Pour lancer le projet, ouvrez un terminal et tapez :
                """)
                
                if "Streamlit" in selected_stack:
                    st.code(f"streamlit run {OUTPUT_DIR}/chemin/vers/main.py")
                else:
                    st.code(f"python {OUTPUT_DIR}/chemin/vers/main.py")
                    
            except GraphRecursionError:
                st.error("⚠️ La limite de récursion a été atteinte. Les agents tournent en rond.")
            except Exception as e:
                st.error(f"Une erreur est survenue : {e}")