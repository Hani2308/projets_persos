# Candidatures spontanées vers le marché caché : conception

Date : 2026-12-10 · Dossier du projet : `candidature-marche-cache/`

## Intention

Outil personnel pour la recherche d'emploi de Hani, utilisé tout de suite. Il fait ce que Candiboost (meilleursjobs.com) vend 20 €/mois, mais de façon transparente et sous son contrôle :

1. trouver des entreprises privées susceptibles d'avoir besoin d'un profil data/IA, même sans offre publiée ;
2. identifier la personne qui décide ;
3. trouver son adresse e-mail ;
4. rédiger une candidature spontanée courte et réellement personnalisée ;
5. l'envoyer au bon rythme, relancer une fois, suivre les réponses.

Le but est de décrocher des entretiens. La valeur « portfolio » passe au second plan : on suit quand même le taux de réponse, parce que c'est ce qui permet d'ajuster le ciblage.

## Cible

- **Postes** : Data Scientist, ML Engineer, Data Analyst (hypothèse tirée du portfolio, réglable dans le profil).
- **Pays** : France, Maroc, Luxembourg. Villes réglables (par défaut : Paris, Lyon, Casablanca, Rabat, Luxembourg-Ville).
- **Entreprises** : privées uniquement, secteur public exclu. Toutes tailles, mais le décideur visé dépend de la taille (voir plus bas).

## Objectifs

- Lancer une campagne complète (recherche → brouillons) en une commande par étape, sans éplucher d'annonces.
- Couvrir les trois pays avec le même processus.
- Laisser Hani relire chaque candidature avant envoi : les brouillons arrivent dans son Gmail.
- Envoyer, relancer et suivre automatiquement une fois les brouillons validés.

## Non-objectifs

- Pas d'interface web : une ligne de commande suffit (une page Streamlit pourra venir plus tard).
- Pas de collecte sur LinkedIn (interdit par ses conditions, risque de blocage du compte).
- Pas d'usage multi-utilisateur ni de revente.
- Pas de garantie de résultat.

## Anti-objectifs (échec même si « ça marche »)

- Ressembler à du spam : texte identique pour tout le monde, volumes élevés, pas de moyen de dire « non merci ».
- Envoyer à des adresses non vérifiées sans que Hani l'ait accepté : les rebonds abîment la réputation de son adresse Gmail.
- Publier dans le dépôt GitHub des données personnelles (CV, contacts, base de suivi, clés).
- Contacter une organisation publique.

## Approches envisagées

| Approche | Pour | Contre |
|---|---|---|
| **A. Script Python + recherche web par IA + registre français** (retenue) | Couvre les 3 pays de la même façon ; gratuit (abonnement Claude seulement) ; Hani garde la main (brouillons) | Qualité des contacts variable hors France ; dépend de la recherche web de Claude |
| B. Base de contacts commerciale (Apollo, Lusha) | Contacts vérifiés, filtre par fonction | 50 à 100 €/mois pour l'API, Maroc mal couvert |
| C. Pas de code, Claude en session | Rien à installer | Rien d'automatique, suivi des relances fragile |

Hani a choisi **A**, avec une contrainte ajoutée ensuite : **tout doit être gratuit, en dehors de son abonnement Claude**. Donc pas de clé API Anthropic (facturée à part) et pas de Hunter.

### Comment Claude est appelé

Le script n'utilise pas l'API Anthropic. Il appelle **Claude Code en mode non interactif** sur l'ordinateur de Hani (`claude -p "<consigne>" --output-format json`, avec l'outil de recherche web autorisé). Cet usage est couvert par l'abonnement de Hani. Conséquences :
- Claude Code doit être installé et connecté à son compte.
- Les quotas d'usage de l'abonnement s'appliquent : traitement par lots (environ 20 entreprises par appel de `mc chercher`), reprise possible après une limite atteinte, sans perdre ce qui est déjà fait.
- Chaque appel demande une sortie JSON validée par le script ; une sortie invalide est redemandée une fois, puis l'élément est mis de côté.
- Les tests simulent `claude -p` ; aucun test n'en dépend réellement.

### Modèle local possible (Ollama)

Hani a demandé à pouvoir utiliser un modèle open source installé sur son ordinateur. Chaque étape a donc un réglage `modele` dans le profil : `claude` (via `claude -p`) ou `ollama` (API locale d'Ollama, nom du modèle réglable, par ex. `qwen2.5:7b`). Les deux passent par une même interface dans le code, pour qu'une étape ne dépende pas du fournisseur.

| Étape | Défaut | Ollama | Pourquoi |
|---|---|---|---|
| Recherche d'entreprises et de décideurs | `claude` | possible en mode « tout local » | Demande la recherche web et peu d'invention ; le portfolio de Hani montre qu'un 7B invente des noms au lieu de les lire |
| Score d'adéquation | `ollama` si disponible, sinon `claude` | oui | Tâche courte et simple ; économise le quota de l'abonnement |
| Rédaction | `claude` | possible | Un 7B écrit un français plus plat ; la relecture de Hani reste obligatoire |
| Classement des réponses | `ollama` si disponible, sinon `claude` | oui | Tâche simple |

**Mode « tout local »** (`modele: ollama` partout) : Ollama ne cherche pas sur le web. Le script fait alors lui-même les recherches via **SearXNG** (moteur de recherche gratuit installé en local avec Docker, adresse réglable), télécharge les pages trouvées et le site de l'entreprise, puis donne au modèle le texte des pages pour qu'il en extraie les informations demandées. Chaque fait retenu doit citer l'URL d'une page réellement téléchargée, sinon il est écarté. Le README avertit que la qualité est plus faible qu'avec Claude.

**Extraction des e-mails sans IA, quel que soit le modèle** : les adresses sont relevées dans le texte des pages téléchargées par une règle de reconnaissance (expression régulière, y compris les formes masquées courantes comme « prenom [at] domaine.com »). Le modèle peut dire quelle adresse correspond au décideur, mais une adresse absente des pages lues n'est jamais acceptée comme « publiée ». Avec Claude, le script télécharge lui aussi l'URL source donnée pour confirmer que l'adresse y figure.

## Fonctionnement

Ligne de commande Python 3.12 : `python -m mc <commande>`. Chaque étape lit et écrit dans une base SQLite locale, donc on peut relancer une étape sans refaire les autres.

### 0. Profil (`profil.yaml`, non versionné ; `profil.exemple.yaml` versionné)

Postes visés, pays et villes, tailles d'entreprise, secteurs à exclure, langue(s), chemin du CV PDF, liens (portfolio GitHub, LinkedIn), 3 à 5 réalisations chiffrées réutilisables (tirées du README du portfolio), quota d'envoi, signature.

### 1. `mc chercher` : trouver les entreprises

- Pour chaque couple (pays, ville), Claude (via `claude -p`, avec recherche web) dresse une liste d'entreprises privées qui ont ou pourraient avoir un besoin data/IA : ESN et cabinets de conseil, fintech, banques et assurances privées, e-commerce, industrie, start-ups. Sortie structurée : nom, site web, ville, taille estimée, secteur, **une raison concrète de les contacter** avec la source (page web, article, offre data publiée récemment ailleurs, levée de fonds…).
- **France** : chaque entreprise est vérifiée dans l'API publique Recherche d'entreprises (`recherche-entreprises.api.gouv.fr`, gratuite, sans clé). On récupère SIREN, effectif et dirigeants, et on écarte les structures publiques (indicateur « service public » et nature juridique). Une entreprise introuvable reste dans la liste, marquée « non vérifiée ».
- **Maroc et Luxembourg** : pas de registre exploitable ; on garde ce que trouve la recherche web, et on exclut le public par consigne et par mots-clés (ministère, office, agence nationale, commune…).
- Dédoublonnage par domaine du site web.
- Score d'adéquation 0-100 donné par Claude à partir du profil, avec la raison en une phrase. Seules les entreprises au-dessus d'un seuil (réglable, 60 par défaut) passent à l'étape suivante.

### 2. `mc enrichir` : trouver le décideur et son e-mail

- Décideur visé selon la taille : moins de 50 personnes → fondateur ou PDG ; 50 à 500 → CTO ou responsable data ; plus de 500 → responsable data/IA, sinon responsable du recrutement tech.
- Nom du décideur : dirigeants du registre (France, petites structures) ; sinon recherche web par Claude (page équipe du site, presse).
- E-mail, sans service payant, par ordre de fiabilité (Claude cherche, le script vérifie la cohérence et applique les règles) :
  1. **publiée** : l'adresse du décideur trouvée telle quelle (site, presse, conférences, dépôts publics), avec l'URL source ;
  2. **probable** : au moins une adresse nominative publiée sur le même domaine révèle le format (`prenom.nom@`, `pnom@`…), appliqué au nom du décideur ; on garde l'adresse témoin et sa source ;
  3. **générique** : adresse publiée de type `recrutement@`, `jobs@`, `careers@`, `contact@` ; l'objet porte « À l'attention de [nom, fonction] ».
- **Jamais d'adresse inventée sans preuve** : sans aucun des trois, l'entreprise est mise de côté.
- Le domaine du mail doit correspondre au site de l'entreprise (pas de webmail).
- Un rebond invalide l'adresse ; si elle était « probable », on retente une fois avec l'adresse générique, sinon l'entreprise est écartée.
- Vérification d'adresse par connexion SMTP directe exclue (souvent bloquée, peu fiable, risquée pour la réputation).

### 3. `mc rediger` : écrire les candidatures

- Claude écrit un e-mail de moins de 150 mots : une accroche sur l'entreprise (la raison trouvée à l'étape 1), ce que Hani peut leur apporter, un ou deux projets du portfolio pertinents avec leur résultat chiffré, une demande simple (un échange de 15 minutes).
- Langue : français par défaut ; anglais si le site de l'entreprise est en anglais (fréquent au Luxembourg).
- Toujours une phrase de sortie : « Si vous n'êtes pas la bonne personne ou que ce n'est pas le moment, dites-le moi simplement et je ne vous relancerai pas. »
- Objet court et sans artifice (pas de faux « Re: »).
- CV en pièce jointe.
- Le brouillon est déposé dans le dossier **Brouillons de Gmail** (IMAP), avec un identifiant pour le retrouver. Hani relit dans Gmail : il corrige ce qu'il veut, ou **supprime le brouillon pour refuser** la candidature.

### 4. `mc envoyer` : envoyer ce qui est validé

- Validation explicite *(choix du constructeur)* : la simple présence d'un brouillon ne vaut pas accord, sinon un brouillon jamais lu partirait. `mc envoyer` affiche les brouillons en attente (entreprise, destinataire, objet, début du texte, tels qu'ils sont **maintenant dans Gmail**, donc avec les corrections de Hani) et demande confirmation, pour le lot entier ou un par un. Seuls les brouillons confirmés partent, par SMTP Gmail.
- Un brouillon supprimé dans Gmail *(choix du constructeur)* : l'entreprise sort de la campagne en cours, sans blocage définitif ; elle pourra revenir dans une campagne future. Une relance supprimée clôt le contact.
- Quota : 15 par jour par défaut (maximum autorisé dans le profil : 30), délais aléatoires de 2 à 8 minutes entre deux envois, uniquement en jours ouvrés, entre 8 h 30 et 11 h 30 heure du destinataire (le Maroc et la France/Luxembourg n'ont pas la même heure). La commande reste ouverte pendant l'envoi ; `--maintenant` envoie sans attendre, pour tester.
- Le brouillon est supprimé après envoi ; Gmail range l'e-mail envoyé dans « Messages envoyés ».

### 5. `mc relancer` et `mc suivi` : relances et réponses

- Lecture des réponses par IMAP (messages reçus de l'adresse ou du domaine du contact) et des rebonds (`mailer-daemon`).
- Claude classe chaque réponse : entretien / intéressé plus tard / redirigé vers quelqu'un / refus / « ne plus me contacter ».
- Réponse « voyez plutôt avec X » *(choix du constructeur)* : signalée dans `mc suivi` avec le nom proposé ; rien n'est envoyé automatiquement. Hani peut l'ajouter et relancer `mc enrichir` puis `mc rediger`.
- « Ne plus me contacter » et les refus vont dans une **liste de blocage** permanente (le domaine n'est plus jamais contacté).
- Relance unique à J+7 ouvrés, dans le même fil (`In-Reply-To`), déposée elle aussi en brouillon, seulement sans réponse ni rebond.
- `mc suivi` affiche un tableau : envoyés, réponses, entretiens, taux par pays et par type d'entreprise ; export CSV.
- `mc purger` supprime les données d'un contact ou de toute la campagne (fin de recherche, RGPD).

### Exécution

Commandes lancées à la main *(choix du constructeur)* : la base et les secrets restent sur l'ordinateur de Hani. `mc envoyer` reste ouvert pendant l'envoi du jour. Le README montre en option une ligne cron pour `mc relancer` et la lecture des réponses. Pas de serveur ni d'exécution dans la CI.

## Contraintes

- **Secrets** dans `.env` (non versionné) : `GMAIL_ADDRESS`, `GMAIL_APP_PASSWORD`. Aucune clé d'API payante. Le mot de passe d'application Gmail suppose la validation en deux étapes activée sur le compte.
- **Données personnelles** : `profil.yaml`, le CV, `data/` (base SQLite) et `.env` sont dans `.gitignore`. Le dépôt ne contient que le code, les tests et l'exemple de profil.
- **RGPD / loi marocaine 09-08** : on ne garde que le nécessaire sur chaque contact (nom, fonction, e-mail pro, source, historique d'envoi), on respecte immédiatement les refus, on peut tout purger.
- **Coût** : zéro en plus de l'abonnement Claude. Registre français, Gmail (IMAP/SMTP avec mot de passe d'application), recherche web via Claude Code, Ollama et SearXNG sont gratuits.
- **Tests** : pytest, tous les appels externes (`claude -p`, API entreprises, IMAP/SMTP) simulés ; job ajouté au workflow CI existant (`.github/workflows/tests.yml`).
- Style du dépôt : un dossier par projet avec `README.md` en français, `requirements.txt`, `Makefile`, `src/`, `tests/`.

## Décisions laissées au constructeur

- Découpage des modules, schéma SQLite, bibliothèque CLI.
- Modèle utilisé par `claude -p` (option `--model`) : laissé au défaut de l'abonnement, réglable dans le profil.
- Modèle Ollama par défaut, et conduite à tenir si Ollama ou SearXNG ne répondent pas (repli sur Claude avec un message clair).
- Format exact des réponses structurées de Claude et des consignes (prompts).
- Méthode de détection de la langue du site.
