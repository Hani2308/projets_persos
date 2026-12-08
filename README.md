# Projets personnels

Projets data et IA, chacun dans son dossier avec son code, ses tests et des résultats mesurés sur des données publiques.

| Projet | Sujet | Résultat clé |
|---|---|---|
| [governed-warehouse-mcp](governed-warehouse-mcp) | Serveur MCP donnant à un agent LLM un accès en lecture, gouverné et audité, à un entrepôt de données (garde SQL sur l'AST, colonnes personnelles protégées, couche sémantique) | 52/52 requêtes malveillantes bloquées, 0/25 faux positif |
| [hybrid-rag-eval](hybrid-rag-eval) | RAG hybride évalué étape par étape : BM25, embeddings denses, fusion, reranker LambdaMART, réponses citées ou abstention | Recall@1 de 0,737 à 0,787 sur 5 928 questions |
| [darija-sentiment](darija-sentiment) | Sentiment de tweets marocains (arabe standard et darija), modèles classiques contre LLM, API FastAPI | Fuite de données mise en évidence : 0,750 annoncé, 0,565 réel |
| [football-analytics](football-analytics) | Modèle d'expected goals et profilage de joueurs pour le recrutement (Serie A 2015/16, StatsBomb) | AUC 0,825, proche du xG commercial StatsBomb |

Chaque dossier a son propre README (installation, commandes, résultats, limites).

Hani Sahir · [LinkedIn](https://www.linkedin.com/in/hani-sahir-702a93277)
