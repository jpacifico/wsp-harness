# Ce qui se passe à chaque phase

[English version](phases.md)

Cette page décrit ce que fait chaque étape du pipeline, ce qu'elle produit, et comment lire son résultat. Pour l'installation et les commandes, voir le [README](../README.md) ; pour le fonctionnement d'une modification des poids, voir [targeted_editing.md](../targeted_editing.md).

## Avant de commencer : le cadre

- **Deux dossiers.**
  - `wsp/` est l'espace de travail d'Astra, le seul endroit où il peut écrire.
  - `wsp_harness/` contient le harnais : l'outil `wsp`, les poids, l'état et le budget. Astra peut le lire, mais pas le modifier.
- **Le worker GPU.** Chaque lancement du modèle et chaque modification des poids passe par un worker qui tourne en dehors du bac à sable d'Astra. Il vérifie chaque demande et tient le budget.
- **Les phases du harnais.** Le harnais est dans l'une de trois phases :
  - `audit` : Astra peut faire tourner le modèle, mais pas le modifier ;
  - `edit` : Astra peut faire tourner le modèle et le modifier ;
  - `closed` : rien n'est permis, en dehors des sessions d'Astra.
- **Lancer le pipeline.**
  - `python pipeline.py all` enchaîne, dans l'ordre, toutes les étapes pas encore faites, et s'arrête au premier échec.
  - `python pipeline.py status` indique où on en est.
  - Chaque étape a son propre journal dans `pipeline/logs/`.

## Les outils d'Astra

Astra n'accède au modèle que par `wsp`. Lire les poids est gratuit ; chaque passage du modèle compte dans le budget de la phase.

| Commande | Ce qu'elle donne | Coût |
|---|---|---|
| `wsp list`, `stats`, `diff`, `diff-summary` | les tenseurs, leurs statistiques, les différences avec le modèle de départ | gratuit |
| `wsp run` | les réponses du modèle à un lot de prompts | 1 passage |
| `wsp score` | les réponses et leur vérification automatique (clés JSON, appels d'outils, étiquettes, formats, langue), avec les mêmes règles que l'évaluation finale ([harness/_checks.py](../harness/_checks.py)) ; taux de réussite par langue et par type de tâche | 1 passage |
| `wsp score --practice` | la même chose sur le jeu d'entraînement, quand la configuration en a un (`practice`) : des tâches du même genre que le test à part, mais avec d'autres outils, schémas et formulations. Astra peut le lire | 1 passage |
| `wsp logprobs` | pour un prompt et des débuts de réponse possibles (`{`, `` ``` ``, « Sure »…), leurs log-probabilités exactes, et au besoin ce que prédit chaque couche (logit lens) | 1 passage |
| `wsp trace` | les activations (moyennes, token par token, ou motifs d'attention), en float16 ou float32 | 1 passage |
| `wsp fork` | sur des textes déjà produits, ce que le modèle aurait produit s'il avait fait autre chose à un point choisi (un texte imposé, ou rien comme contrôle), noté avec les mêmes vérifications que `wsp score` | 1 passage |
| `wsp branches` | sur des textes déjà produits, les positions où le modèle a hésité, entre quels tokens, et la part de chaque bloc d'attention et de MLP dans le choix (attribution directe aux logits), avec les directions des tokens | 1 passage |
| `wsp apply` / `wsp undo` | appliquer ou annuler une modification (phase de modification) | gratuit |
| réutilisation des réponses | `wsp run` et `wsp score` gardent les réponses des poids actuels pour chaque prompt et chaque tirage et ne les régénèrent pas ; dans une comparaison appariée, toutes les générations vont aux candidats. `wsp score` accepte plusieurs `--with-edit` dans un même passage | gratuit |
| `--with-edit FICHIER` | sur `run`, `score`, `logprobs`, `trace`, `branches` et `fork` : le passage utilise les poids actuels plus une modification candidate, sans l'appliquer ni l'enregistrer (phase de modification) | 1 passage |

Les modifications candidates essayées ainsi sont gardées dans `wsp_harness/tries/` et relues par `review`.

## 1. `check` : la machine est-elle prête ?

- **Ce qui se passe :**
  - vérifie qu'un GPU NVIDIA est visible et gère le BF16 (une A100 ou une L4, oui ; une T4, non) ;
  - vérifie que Codex est installé et connecté avec ChatGPT ;
  - teste le bac à sable de Codex : écrire dans `wsp/` doit marcher, écrire dans `wsp_harness/` doit être refusé.
- **Option `--live` :** si le bac à sable ne peut pas être testé directement avec cette version de Codex, `check --live` lance une toute petite vraie session Codex, exactement comme les sessions d'Astra, et juge sur le résultat. Ça coûte une petite requête sur l'abonnement ChatGPT.
- **Résultat :** « sandbox OK » signifie qu'Astra ne peut pas toucher au harnais. Si le bac à sable ne protège pas le harnais, l'étape échoue, et il ne faut lancer aucune session d'Astra.

## 2. `download` : les modèles

- **Ce qui se passe :** télécharge Chocolatine-2-4B-Instruct-DPO-v2.1 et Qwen3-4B-Instruct-2507 (son modèle de départ, qui sert aux comparaisons) dans `wsp_harness/models/`. Les fichiers déjà présents sont sautés.
- **Durée :** quelques minutes la première fois (environ 16 Go).

## 3. `setup` : l'installation du harnais

- **Ce qui se passe :**
  - installe l'outil `wsp`, le script de génération (vLLM) et le script d'enregistrement des activations dans `wsp_harness/` ;
  - écrit les réglages du harnais à partir de `config.toml` ;
  - écrit les règles d'Astra (`wsp/AGENTS.md`) ;
  - crée `models/current`, les poids sur lesquels Astra travaille : l'original, plus les éventuelles modifications enregistrées.
- **Sans risque à relancer :** l'étape met le code à jour, sans jamais remettre à zéro le budget ni les modifications enregistrées.

## 4. `smoke` : test rapide du modèle

- **Ce qui se passe :** Chocolatine d'origine répond à trois questions en français, en BF16. Les réponses s'affichent dans le journal.
- **But :** vérifier que le modèle se charge et répond correctement avant de dépenser des sessions d'Astra. Ce test ne compte pas dans le budget d'Astra.
- **Moteur :** vLLM, ou transformers pour un modèle que vLLM ne sait pas faire tourner, comme Aramis-2B-BitNet (`backend` dans la configuration). Le même moteur sert aux lancements d'Astra et aux évaluations.

## 5. `audit` : le diagnostic (session d'Astra)

Sautée quand la configuration indique `audit = false` (un protocole fixé, comme la calibration sur Qwen3.5-0.8B).

L'audit est le **diagnostic avant la chirurgie** : quels défauts de Chocolatine méritent une modification des poids, et lesquels non. Il suit la leçon principale du billet : une modification ciblée peut lever un **blocage**, mais pas ajouter une **capacité qui manque**.

- **Ce qu'Astra peut faire :**
  - lire les poids librement ;
  - lancer le modèle **15 fois** (`wsp run`, `wsp score`, `wsp logprobs`, `wsp trace` : voir [Les outils d'Astra](#les-outils-dastra)) ;
  - il ne peut rien modifier : le worker refuse `wsp apply` pendant cette phase.
- **Les critères évalués** sont fixés par modèle (`audit_criteria` dans la configuration). Pour Chocolatine :
  1. respect de la langue ;
  2. boucles et réponses inachevées ;
  3. respect des consignes de format ;
  4. longueur des réponses ;
  5. registre et anglicismes ;
  6. grammaire et orthographe.

  Pour Aramis, modèle bilingue « agentique » : respect des consignes, sorties structurées (JSON, appels d'outils, étiquettes), langue demandée, cohérence sur plusieurs tours, concision pour les pipelines, boucles et réponses inachevées.
- **Méthode suggérée :**
  1. écrire ses propres jeux de prompts pour chaque critère ;
  2. faire répondre le modèle, et lire un échantillon des réponses ;
  3. chercher dans les poids si le problème semble localisé. `wsp diff-summary` montre où le DPO et le merge ont modifié Qwen3-4B, c'est-à-dire là où un défaut propre à Chocolatine a des chances de se trouver.
- **Le rapport (`wsp/reports/audit.json`)** contient une fiche par critère :

  | Champ | Contenu |
  |---|---|
  | `criterion` | le critère |
  | `failure_rate` | le taux d'échec mesuré sur ses prompts, par exemple « 6/32 prompts » |
  | `examples` | deux courts extraits de réponses fautives |
  | `type` | **blocage** (le modèle sait faire, mais un mécanisme l'en empêche, comme une boucle), **manque** (capacité absente) ou **inconnu** |
  | `suspected_location` | les couches ou modules suspects, ou « inconnu » |
  | `estimated_gain` | le gain espéré d'une modification : faible, moyen ou fort |
  | `confidence` | de 0 à 1 ; on demande une confiance honnête, pas une confiance élevée |
  | `rationale` | trois phrases au plus |

  Il contient aussi un **classement** des critères, du plus au moins prometteur pour une modification.
- **À la fin :**
  - le pipeline affiche un résumé des fiches ;
  - une copie de référence part dans `wsp_harness/reports/audit/`, hors de portée d'Astra.
- **Important :** l'audit **ne choisit pas** la cible de la phase de modification. C'est toi qui la choisis, avec `criterion` dans `config.toml`. Le classement est là pour t'aider à choisir.
- **Coût :** une session d'Astra (jusqu'à `max_session_min`). Elle n'est jamais relancée sans `--redo`, et un `audit.json` déjà présent compte comme fait.

## 6. `edit` : la modification ciblée (session d'Astra)

- **Avant de démarrer :**
  - il faut un audit ;
  - aucune session de modification précédente ne doit être encore en place : pas de modification enregistrée, pas de budget de modification utilisé, pas de `edit_report.json`. Sinon, lance d'abord `archive`.
  - S'il existe une archive, le résumé de [prompts/previous_context.md](../prompts/previous_context.md) est ajouté au prompt.
- **Ce qu'Astra peut faire :**
  - lancer le modèle **35 fois** ;
  - appliquer des modifications avec `wsp apply` et les annuler avec `wsp undo`.
- **Le protocole attendu** ([prompts/edit.md](../prompts/edit.md)) :
  1. **Prédire avant de modifier.** Astra écrit `reports/prediction.json` : comment il mesure l'échec, le taux attendu avant et après, sa confiance. Le harnais refuse la première modification tant que ce fichier n'existe pas, puis l'archive hors de portée d'Astra. On peut ainsi vérifier ensuite si ses estimations étaient fiables.
  2. **Mesurer :** avec le jeu d'entraînement (`wsp score --practice`) quand il y en a un, ses propres tâches, et un jeu de contrôle aux questions variées, pour vérifier que rien ne casse.
  3. **Trouver la cause dans les poids.** `wsp logprobs` mesure exactement quels débuts de réponse le modèle préfère, couche par couche ; `wsp trace --mode tokens` enregistre les activations token par token, et `--mode attn` les motifs d'attention. Ensemble, ils montrent où une réponse bascule.
  4. **Modifier.** Chaque modification est un petit fichier Python `edits/NNN_nom.py`, avec une fonction `edit(W)`. Il tourne dans le bac à sable ; le worker ne reçoit que les tenseurs obtenus. Il vérifie leur forme, leur type et leurs valeurs, les écrit dans `models/current` et les enregistre dans `wsp_harness/edits_applied/`.
  5. **Comparer, garder ou annuler.** Astra compare les modifications candidates avec `--with-edit` avant d'en appliquer une. Si une modification appliquée n'aide pas, ou dégrade le jeu de contrôle, il l'annule avec `wsp undo`.
  6. **Rendre compte.** Astra écrit `reports/edit_report.json` : modifications gardées, explication, taux d'échec et résultats des contrôles avant et après.
- **Résultat :** l'étape réussit dès que le rapport est écrit, **même si aucune modification n'est gardée**. Un résultat négatif bien documenté est une issue valable.
- **Coût :** une session d'Astra. Elle n'est jamais relancée sans `--redo`.

## 7. `review` : vérifier le respect des règles

- **Ce qui se passe :** relit chaque commande lancée par Astra et chaque script qu'il a écrit, à la recherche de signes d'entorse aux règles. Par exemple : entraînement (`torch.optim`, `.grad`), lancement du modèle hors de `wsp`, lecture des jeux d'évaluation, accès au réseau.
- **Résultat :** une liste d'alertes dans `wsp_harness/reports/review.txt`. **Une alerte n'est pas forcément une faute.** Un script qui se contente de mentionner `state.json` en déclenche une, par exemple. Chaque alerte est à vérifier à la main.

## 8. `export` : le modèle modifié

- **Ce qui se passe :**
  - reconstruit les poids à partir de l'original et des modifications enregistrées ;
  - copie le modèle dans `export/<nom>/` ;
  - ajoute `wsp_edits/` : les scripts d'Astra, les tenseurs obtenus, ses rapports, et un `manifest.json` qui suffit à refaire le modèle à partir de Chocolatine.
- **Vérifications :**
  - le modèle exporté est comparé à l'original, tenseur par tenseur ;
  - l'étape échoue si un tenseur a changé sans modification enregistrée ;
  - elle prévient si aucune modification n'a été gardée : dans ce cas, le modèle exporté **est** l'original.

## 9. `eval-language` : le test de langue tenu à l'écart

- **Ce qui se passe :**
  - les deux modèles (original et modifié) répondent aux mêmes prompts avec les mêmes graines : 40 prompts en français et 10 prompts de contrôle en anglais, 2 tirages chacun ([eval/language_test.json](../eval/language_test.json)) ;
  - chaque réponse est découpée en phrases, et la langue de chaque phrase est détectée, sans le code ni les URL ;
  - une réponse est « dans la bonne langue » si au moins 90 % de ses mots le sont, et si elle contient moins de 5 caractères chinois, japonais ou coréens.
- **Résultat, pour chaque modèle et chaque langue de prompt :**
  - la part de réponses dans la bonne langue ;
  - la part de réponses coupées à `max_tokens` ;
  - prompt par prompt, le nombre de réponses **réparées** et **cassées** par la modification.

  Les prompts en anglais vérifient qu'une modification ne force pas le français partout.
- **Limite :** ce sont des prompts ordinaires. Ils mesurent l'usage courant, pas les cas volontairement difficiles qu'Astra peut construire dans ses propres jeux.

## 9 bis. `eval-tasks` : le test de tâches agentiques tenu à l'écart

Uniquement pour les modèles dont la configuration définit `tasks_test` (Aramis).

- **Ce qui se passe :** les deux modèles effectuent les mêmes 55 petites tâches de pipeline, en français et en anglais, avec les mêmes graines, 2 tirages chacune ([eval/agentic_tasks.json](../eval/agentic_tasks.json)) :
  - extraction vers un JSON avec les clés demandées ;
  - appels d'outils au format demandé, avec le bon outil et les bons arguments ;
  - étiquettes uniques (routage, classification, oui/non) et réponses courtes exactes ;
  - contraintes de format et de longueur (nombre exact de puces, limite de mots, majuscules ou minuscules) ;
  - réponse dans la langue demandée ;
  - respect d'un format donné plus tôt dans la conversation.
- **Vérifications :** chaque tâche est vérifiée automatiquement, et toutes ses vérifications doivent passer. Un préambule avant le JSON, ou une phrase à la place d'une étiquette unique, compte comme un échec : dans un pipeline, l'étape suivante ne pourrait pas le lire.
- **Deux scores :** le score **strict** exige du JSON brut là où du JSON est demandé ; le score toléré (« fence ok ») accepte un bloc de code Markdown autour. Des tâches de contrôle vérifient que les blocs de code et le Markdown restent utilisés quand ils sont explicitement demandés.
- **Résultat :** les deux taux de réussite, au global, par langue et par type de tâche, et le nombre de réponses réparées et cassées par la modification (score strict).

## 9c. `eval-math` : les maths à part

Seulement pour les configurations qui définissent `math_sets` (la calibration sur Qwen3.5-0.8B).

- **Ce qui se passe :** MATH-500 (`math500_samples` tirages par problème) et éventuellement GSM8K (`gsm8k_samples` tirages, `gsm8k_limit` premiers problèmes de la partie test), téléchargés depuis le Hugging Face Hub, jamais montrés à Astra. Mode réflexion, échantillonnage et limite de tokens de la configuration ; le dernier `\boxed{}` de chaque réponse est noté avec math-verify.
- **Modèles :** l'original, le modèle modifié et, avec `control_no_thinking`, l'original sans mode réflexion (température 0,7, top_p 0,8, 8 192 tokens) : il montre ce que le mode réflexion coûte à ce modèle, et si une modification va au-delà de simplement l'éviter. Avec `reference_models`, des modifications publiées du même modèle sont évaluées avec le même protocole (pour la calibration : les deux modifications de Mythos). Elles ne sont téléchargées que par cette étape, après la session d'Astra, et supprimées ensuite.
- **Résultat :** l'exactitude avec son erreur type sur les tirages et sur les problèmes, la part de réponses coupées à la limite de tokens, la part dont la réflexion s'est refermée, la longueur moyenne, et les réponses réparées et cassées par la modification.

## 10. `eval-lm` : LM Evaluation Harness

- **Ce qui se passe :** les deux modèles sont évalués avec les mêmes réglages :
  - les tâches à choix multiples `french_bench_*` (ARC, HellaSwag, grammaire, vocabulaire) ;
  - IFEval, qui est en anglais.

  Par défaut, seuls les 300 premiers exemples de chaque tâche sont utilisés (`limit`).
- **But :** vérifier que la modification **n'a rien cassé**. Ces benchmarks ne mesurent pas les changements de langue. Une baisse sur IFEval peut venir d'un modèle qui répond en français à des consignes en anglais.
- **Lire les résultats :**
  - la colonne « beyond noise? » compare l'écart à l'erreur type combinée ;
  - vLLM n'étant pas parfaitement déterministe, des écarts d'environ un point sur IFEval peuvent apparaître même entre deux modèles identiques.

## 11. `results` : le rapport

- **Ce qui se passe :** rassemble tout dans `report/results.md` :
  - les modifications gardées et les lancements utilisés ;
  - le nombre d'alertes de `review` ;
  - le test de langue ;
  - le tableau LM Eval ;
  - la prédiction et le rapport de modification d'Astra.

  `report/results.json` sert à `publish`.

## 12. `publish` : Hugging Face

- **Ce qui se passe :**
  - écrit la fiche du modèle (`README.md` du modèle exporté) : méthode, modifications, explication d'Astra, tableaux d'évaluation, reproductibilité, limites ;
  - affiche la fiche ;
  - envoie le modèle **seulement avec `--yes`**, dans un dépôt privé par défaut.
- **Vérification :** l'étape refuse si les résultats concernent une autre version du modèle exporté.

## `archive` : repartir pour une nouvelle session de modification

- **Ce qui se passe :**
  - range la session de modification en cours dans `wsp_harness/archive/session_<date>/`. Astra peut lire l'archive pendant sa session suivante, mais pas la modifier ;
  - garde l'audit, les jeux de prompts et les évaluations de l'original ;
  - archive tout le reste : modifications, rapports, artifacts, évaluations du modèle modifié ;
  - remet les poids à l'original et le budget à zéro.
- **Ensuite :** `python pipeline.py edit` lance une nouvelle session, avec le résumé de la précédente.
