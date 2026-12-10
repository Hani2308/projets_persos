# Projets personnels

Projets data et IA, chacun dans son dossier avec son code, ses tests et des résultats mesurés sur des données publiques.

| Projet | Sujet | Résultat clé |
|---|---|---|
| [governed-warehouse-mcp](governed-warehouse-mcp) | Serveur MCP donnant à un agent LLM un accès en lecture, gouverné et audité, à un entrepôt de données (garde SQL sur l'AST, colonnes personnelles protégées, couche sémantique) | 52/52 requêtes malveillantes bloquées, 0/25 faux positif |
| [hybrid-rag-eval](hybrid-rag-eval) | RAG hybride évalué étape par étape : BM25, embeddings denses, fusion, reranker LambdaMART, réponses citées ou abstention | Recall@1 de 0,737 à 0,787 sur 5 928 questions |
| [darija-sentiment](darija-sentiment) | Sentiment de tweets marocains (arabe standard et darija), modèles classiques contre LLM, API FastAPI | Fuite de données mise en évidence : 0,750 annoncé, 0,565 réel |
| [football-analytics](football-analytics) | Modèle d'expected goals et profilage de joueurs pour le recrutement (Serie A 2015/16, StatsBomb) | AUC 0,825, proche du xG commercial StatsBomb |
| [churn-explainer](churn-explainer) | Churn télécom explicable : probabilité et 3 raisons SHAP par client, seuil fixé par un coût métier, [app Streamlit](https://churn-explainer-z7znascunlmzuxdxvzqz3c.streamlit.app/) | Coût de rétention −8 % contre aucune action, ROC-AUC 0,839 |

Les trois projets LLM ont aussi été évalués avec des petits modèles locaux (qwen2.5 3B et 7B via Ollama, sur CPU). Les résultats sont moins flatteurs que les démos habituelles, et c'est justement l'intérêt :

- **MCP** : avec un 7B, la couche sémantique déplace les erreurs sans les réduire (10/18 dans les deux modes). Le modèle invente des noms de métriques au lieu de lire `list_metrics`. Les deux demandes de données personnelles ont été refusées.
- **RAG** : EM 0,43 sur les questions avec réponse, abstention sur 70 % des questions sans réponse. La vérification des citations bloque 19 hallucinations, mais coûte 15 bonnes réponses.
- **Darija** : le modèle classique reste devant (0,548 contre 0,522). Les exemples few-shot choisis par similarité font passer le 3B de 0,425 à 0,578 sur la darija.

Chaque dossier a son propre README (installation, commandes, résultats, limites).

Hani Sahir · [LinkedIn](https://www.linkedin.com/in/hani-sahir-702a93277)
