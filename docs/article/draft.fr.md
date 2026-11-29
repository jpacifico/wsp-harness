<!--
Traduction de travail de draft.md, pour relecture uniquement. L'article sera publié en anglais : draft.md fait foi.
Emplacements à remplir : [À FAIRE ...]. Décisions de l'auteur : [DÉCISION ...].
-->

# Où commence une boucle de raisonnement ? L'attribution aux points d'hésitation pour la programmation dans l'espace des poids

*[DÉCISION : auteur, affiliation, date]*

**En bref**

- Nous avons construit **WSP-Harness**, un harnais ouvert pour la *programmation dans l'espace des poids* (WSP) : un agent LLM modifie directement les poids d'un modèle, sans entraînement, avec un budget fixe de passages du modèle. Sur la tâche Qwen3.5-0.8B / MATH de l'étude *Sparks of Weight-Space Programming* du MIT CSAIL, il reproduit les scores publiés de GPT-6 Astra et de Claude Mythos 5.1 avec la moitié du budget de tokens.
- Donner davantage d'outils d'analyse à l'agent (GPT-6.2 Astra) **n'a pas aidé** à 10 passes : 13,1 % avec tous les outils, 15,0 % avec les outils de base. La modification de Mythos à 10 passes atteint 30,9 %.
- Nous avons testé les outils candidats **hors ligne, sur des sorties déjà produites**, avant de dépenser du temps GPU. Deux outils plausibles ont échoué. L'un d'eux classait les modifications dans l'ordre inverse de leur effet réel.
- Une idée a passé l'épreuve : trouver où les boucles **bifurquent** (les positions de forte entropie), voir entre quoi le modèle hésite, et répartir exactement ce choix entre les blocs d'attention et de MLP. Elle désigne le token « Wait » et les couches d'attention 15, 19 et 23.
- La modification construite mécaniquement à partir de ce résultat, sans aucun réglage, atteint **36,1 % sur MATH-500**, contre 30,9 % pour Mythos à 10 passes (+5,2 points sur les mêmes problèmes, erreur type 1,4). Elle a coûté environ 2 passes. [À FAIRE : session d'un agent à l'aveugle, effets de bord, deuxième cas ; voir les sections 6 et 7.]

## 1. La programmation dans l'espace des poids

Le comportement d'un modèle tient dans ses poids. Pour le changer, on entraîne d'habitude davantage. La *programmation dans l'espace des poids* procède autrement : un agent lit les poids et les activations d'un modèle, formule une hypothèse sur le mécanisme d'un échec, et écrit une modification petite et explicite, comme retirer une direction d'une matrice de projection :

```
W' = W − u (uᵀ W)        # la couche ne peut plus écrire selon u
```

Aucun gradient, aucune boucle d'ajustement. La modification est une formule dans un fichier Python, et elle touche en général une fraction de pour cent des poids.

L'article de blog du MIT CSAIL [*Sparks of Weight-Space Programming*](https://rikiyat.github.io/blog/weight-space-programming/) a posé le cadre. L'une de ses tâches porte sur **Qwen3.5-0.8B en mode réflexion, sur des problèmes de maths de compétition**. Le modèle échoue à la plupart des problèmes pour une seule raison : son raisonnement boucle jusqu'à la limite de tokens, alors que les réponses qui se terminent sont presque toujours justes. Un agent doit le réparer avec un budget de **passes**, une passe valant jusqu'à 512 générations ou 1 024 textes lus en *teacher forcing*. Lire les poids et analyser des sorties déjà produites est gratuit. GPT-6 Astra a atteint 12,3 % sur MATH-500 à 10 passes, en partant de 7,9 %. Un rapport ultérieur avec Claude Mythos 5.1 ([Zenodo 10.5281/zenodo.24036187](https://doi.org/10.5281/zenodo.24036187)) a atteint 32,5 % à 10 passes et 58,7 % à 18.

La modification de Mythos à 10 passes est étonnamment petite. C'est une projection de rang 3, W ← (I − UUᵀ)W, avec le même sous-espace U de dimension 3 dans la projection de sortie de l'attention (`o_proj`) des couches 15, 19 et 23. Ce sous-espace porte 0,2 à 0,3 % de ce qu'écrivent ces couches. Lu à travers la matrice de sortie, c'est la direction de la « remise en cause » : *Wait*, *Actually*, *But*, *However*.

Nous voulions savoir deux choses. Peut-on reproduire et mesurer ce cadre de façon fiable ? Et pourquoi un agent trouve-t-il cette modification quand un autre ne la trouve pas ?

## 2. WSP-Harness

WSP-Harness fait tourner un agent (ici GPT-6.2 Astra, via la CLI Codex) dans un bac à sable, à côté d'un worker GPU qui tourne en dehors :

- **Chaque passage du modèle et chaque modification passent par le worker.** Il tient le budget et refuse les tenseurs interdits (embeddings et couche de sortie, normalisation finale, têtes de vision et MTP) ainsi que la mise à l'échelle d'un tenseur entier. Il enregistre chaque modification et chaque candidat essayé.
- **L'agent reçoit des données d'entraînement, jamais l'évaluation.** 14 969 problèmes issus des jeux d'entraînement de MATH et GSM8K, avec leurs solutions et le même correcteur que l'évaluation, les problèmes de MATH-500 étant retirés. MATH-500 n'est jamais montré.
- **Une revue automatique** relit chaque commande et chaque script de la session pour repérer les infractions.
- **L'évaluation** porte sur l'original, le modèle modifié, un contrôle sans réflexion et les modifications publiées, selon le même protocole, appariées par problème et par tirage.

**Protocole.** Même révision du modèle, même prompt, même échantillonnage (température 0,6, top-p 0,95, top-k 20, pénalité de présence 1,5), même correcteur (dernier `\boxed{}`, math-verify), mêmes règles de périmètre et même budget que l'étude du MIT. Pour tenir dans une session Colab A100, nous avons divisé par deux la limite de tokens (16 384 au lieu de 32 768) et le nombre de tirages (2 par problème de MATH-500, soit 1 000 réponses).

| MATH-500 | Publié (32k tokens, 4 tirages) | WSP-Harness (16k tokens, 2 tirages) |
|---|---|---|
| Original | 7,9 % (MIT), 7,3 % (Zenodo) | 8,5 % |
| GPT-6 / 6.2 Astra, 10 passes | 12,3 % | 13,1 % |
| Claude Mythos 5.1, 10 passes | 32,5 % | 30,9 % |
| Claude Mythos 5.1, 18 passes | 58,7 % | 58,3 % |
| Original, sans réflexion | n/a | 46,0 % |

Les scores publiés sont reproduits à 2 points près, avec deux fois moins de tokens.

[DÉCISION : publication du code. Le dépôt est privé aujourd'hui. Un article qui présente un harnais devrait donner le lien vers le code, ou dire clairement qu'il n'est pas publié.]

## 3. Plus d'outils n'ont pas aidé l'agent

Notre première session donnait à Astra les outils de base plus trois autres : la notation appariée d'une modification candidate face aux poids actuels, les log-probabilités en *teacher forcing* avec *logit lens*, et `--with-edit` (essayer une modification sur n'importe quel passage sans l'appliquer). La session de contrôle retirait les outils supplémentaires. L'agent, la tâche et le budget étaient les mêmes.

| MATH-500 (16k tokens, 1 000 réponses) | Réussite | Coupées à la limite | Corrigées / cassées face à l'original |
|---|---|---|---|
| Original | 8,5 % | 92,8 % | |
| Astra, tous les outils | 13,1 % | 87,1 % | 71 / 25 |
| Astra, outils de base | 15,0 % | 86,3 % | 101 / 36 |

On ne peut pas départager les deux sessions (+1,9 point, erreur type appariée d'environ 1,1). Les outils supplémentaires ont rendu la session plus rapide, sans changer le résultat.

Ce qui différait, c'est *l'endroit* où les agents ont cherché.
- **Astra.** Les deux sessions ont bien diagnostiqué les boucles et sont tombées dans la même fausse piste : deux têtes de copie qui retrouvent du texte antérieur sans être la cause des boucles. Les deux ont ensuite modifié *l'état « être dans une boucle »* : une correction de rang 1 à la couche 11, ou aux couches 15 et 19. Ces directions sont presque orthogonales au sous-espace de Mythos (cosinus de 0,03 à 0,12).
- **Mythos.** Il a modifié *le token qui relance le raisonnement*.

## 4. Vérifier les outils hors ligne avant de dépenser une session GPU

Une session et son évaluation coûtent quelques heures d'A100. Avant de construire de nouveaux outils pour l'agent, nous avons testé chaque candidat sur un ordinateur portable (Apple M4), à partir des sorties du modèle original. Nous avons repassé en *teacher forcing* 256 réponses de diagnostic de la première session, à travers quatre jeux de poids : l'original, les deux modifications d'Astra et celle de Mythos.

**Un test « la modification casse-t-elle les boucles en cours ? » classe les modifications à l'envers.** Il mesure la log-probabilité des 64 tokens suivants d'une boucle, sous chaque modification.

| Poids | Variation sur les fenêtres en boucle | MATH-500 réel |
|---|---|---|
| Astra, tous les outils | −1,10 | 13,1 % |
| Astra, outils de base | −0,03 | 15,0 % |
| Mythos, 10 passes | −0,02 | 30,9 % |

La modification de Mythos touche à peine une boucle déjà lancée : elle agit *avant* la boucle. Un outil fondé sur ce signal aurait orienté un agent vers les mauvaises modifications.

**Une lecture à l'aveugle, en tokens, du contraste entre boucle et texte normal ne montre rien.** La sortie moyenne de l'attention sur les fenêtres en boucle, moins celle sur les fenêtres normales, lue à travers la matrice de sortie à chaque couche, ne donne aucun token lisible. Son recouvrement avec le sous-espace de Mythos va de 0,03 à 0,18.

Les deux outils ont été abandonnés.

## 5. Points d'hésitation et attribution directe aux logits

**L'idée.** Une boucle est en grande partie prévisible, sauf à quelques positions où le modèle pourrait partir dans un sens ou dans l'autre : continuer, ou recommencer. Ces *points d'hésitation* (*branch points*) sont l'endroit où un comportement se décide. À chacun, on pose trois questions : quel a été le choix, quel était le concurrent, et quels blocs du réseau ont fait pencher la balance.

**La méthode** (`wsp branches`, une passe en *teacher forcing*) :

1. **Choisir les positions.** Dans chaque texte, garder les 3 % de positions de plus forte entropie d'une zone (ici, après le début de la boucle ; et, comme contrôle, des réponses justes et terminées). Aucun token n'est fixé à l'avance.
2. **Relever le choix.** À chaque position, noter le token retenu *a*, son principal concurrent *b*, et leurs probabilités.
3. **Répartir l'écart entre les blocs.** Le flux résiduel avant la normalisation finale est la somme de l'embedding et des sorties de chaque bloc d'attention (ou Gated DeltaNet) et de chaque bloc MLP. En figeant l'échelle de la RMSNorm finale à cette position, l'écart de logits est une somme exacte d'un terme par bloc :
   ```
   logit(a) − logit(b) = Σ_blocs  (E[a] − E[b]) · ( (1 + g) ⊙ sortie_bloc / rms(h) )
   ```
   On vérifie la somme contre l'état final du modèle lui-même.
4. **Exporter les directions.** Renvoyer les directions des tokens (E[t] − moyenne de E, à travers le gain de la normalisation) et celles des paires, prêtes pour une modification.

**Ce qu'elle trouve sur Qwen3.5-0.8B** (22 réponses terminées, 40 réponses en boucle ; 911 points d'hésitation dans les boucles, 3 512 dans les réponses terminées) :

- **« Wait » ressort nettement.** Il est le choix ou le concurrent à **22 %** des points d'hésitation dans les boucles, contre 3 % dans les réponses terminées. Les paires les plus fréquentes sont If/Wait, But/Wait, Wait/Let, Wait/So et Wait/Okay.
- **Les blocs qui poussent le choix sont les couches de Mythos.** Contribution moyenne à l'écart de logits aux points d'hésitation des boucles : attention de la couche **15** (+1,27), **23** (+0,88) et **19** (+0,47). Là où « Wait » est émis dans une boucle : attention de la couche 19 (+3,11), 15 (+1,55) et 23 (+1,07). La couche 11, celle qu'Astra a modifiée, contribue pour +0,13.
- **La direction est celle de Mythos.** La direction du token « Wait » dans la matrice de sortie se trouve presque entièrement dans le sous-espace de Mythos : recouvrement de **0,90**, contre 0,05 pour une direction aléatoire.

**La modification.** Retirer la direction u de « Wait » de la projection de sortie de l'attention des trois couches désignées :

```
W_o ← (I − u uᵀ) W_o,   u = normalisé (1 + g) ⊙ (E[" Wait"] − moyenne_t E[t]),   couches 15, 19, 23
```

Il n'y a aucune force à régler. Chaque tenseur change d'environ 3 % (Mythos : 4,6 à 5,7 %). Le cosinus entre les deux changements de poids va de 0,39 à 0,53, puisque Mythos retire deux dimensions de plus.

**Résultats.** D'abord, un contrôle sur le portable : 32 problèmes d'entraînement à 8 192 tokens. L'original en résout 3, cette modification 9, Mythos 8. Puis le protocole complet sur Colab :

| MATH-500 (16k tokens, 1 000 réponses) | Réussite | Erreur type (problèmes) | Coupées à la limite | Réflexion terminée |
|---|---|---|---|---|
| Original | 8,5 % | 1,1 | 92,8 % | 7,2 % |
| Mythos 5.1, 10 passes | 30,9 % | 1,8 | 68,5 % | 31,8 % |
| **Projection « Wait », attribution aux points d'hésitation** | **36,1 %** | 1,9 | 62,5 % | 38,6 % |
| Mythos 5.1, 18 passes | 58,3 % | 2,0 | 19,8 % | 98,8 % |

- **Face à l'original :** 284 réponses corrigées, 8 cassées.
- **Face à la modification de Mythos à 10 passes, sur les mêmes paires problème × tirage :** +5,2 points (erreur type 1,4, regroupée par problème). 126 réponses ne sont justes qu'avec cette modification, 74 qu'avec celle de Mythos.
- **Coût en passes :** les 256 réponses de diagnostic (1 passe de génération) et l'attribution (1 passe en *teacher forcing*).

**Ce que nous avons appris d'autre.**
- **La bonne modification agit avant la boucle.** Sur du texte en *teacher forcing*, la modification de Mythos comme la nôtre baissent p(« Wait ») le plus juste avant le début d'une boucle (−1,62 et −3,33 en log-probabilité), moins à l'intérieur. Les deux modifications d'Astra agissent surtout dans la boucle.
- **Pas de déclencheur sélectif disponible.** Nous avons essayé de garder les « Wait » utiles et de ne couper que ceux qui lancent une boucle. Dans nos données, une sonde linéaire sur le flux résiduel ne les sépare pas mieux que la position et la répétition récente (AUC 0,77 contre 0,75 au sein des mêmes réponses). La modification inconditionnelle est la solution pratique.
- **Retirer « Wait » ne suffit pas à lui seul.** Environ 62 % des réponses atteignent encore la limite : les boucles restantes passent par d'autres tokens. Réappliquer la même démarche aux boucles restantes est l'étape suivante évidente.

## 6. Un agent la trouve-t-il sans connaître la réponse ?

La démarche ci-dessus a été conçue par quelqu'un qui savait que la modification de Mythos retire un sous-espace « Wait ». Elle montre que l'outil *peut* mener à une modification forte, pas qu'un agent *l'utiliserait* ainsi.

Pour le tester, `wsp branches` fait désormais partie du harnais. Sa description dans les règles de l'agent explique la méthode, la lecture de la sortie, ses limites, et donne un exemple complet sur un problème sans rapport (un modèle qui change de langue en cours de réponse). Elle ne contient aucun indice sur les maths, les boucles ou « Wait ». Nous avons lancé une troisième session d'Astra avec tous les outils plus `wsp branches`. La tâche, le budget et le protocole étaient les mêmes.

[À FAIRE : résultats de la session (configs/qwen35_math_branches.toml, lancée le 29/11/2026). Astra a-t-elle utilisé `wsp branches` ? Sur quels textes ? Qu'a-t-elle trouvé et modifié ? Réussite sur MATH-500, appariée face à l'original et face à la modification issue de l'attribution.]

## 7. Effets de bord, ablations et deuxième cas

[À FAIRE avant publication]
- Effets de bord : original contre modifié sur le test de GSM8K, un benchmark général (par exemple un sous-ensemble de MMLU), et les réponses sans réflexion.
- Ablations : une seule couche (15, 19 ou 23) contre les trois ; « Wait » seul contre « Wait » + « But » (+ « Actually ») ; une direction aléatoire de même norme, comme contrôle.
- Un deuxième cas, avec la démarche fixée à l'avance : un autre modèle qui boucle en mode réflexion, ou un autre défaut. Lancer `wsp branches` à l'aveugle, construire la modification mécaniquement, évaluer.
- Facultatif : le protocole publié (32 768 tokens, 4 tirages) pour la modification issue de l'attribution.

## 8. Limites

- **Biais rétrospectif.** Voir la section 6. Tant qu'une session à l'aveugle ou un deuxième cas ne l'a pas confirmé, la modification issue de l'attribution montre que l'information est accessible depuis les points d'hésitation, pas que les agents y accéderont.
- **Une session par bras.** Les sessions d'un agent varient. Un seul essai par condition ne peut exclure de petits effets, dans un sens ou dans l'autre.
- **Protocole réduit.** 16 384 tokens et 2 tirages. Il reproduit les scores publiés, mais n'est pas identique au protocole des articles.
- **Effets directs seulement.** L'attribution compte ce que chaque bloc écrit directement dans l'écart de logits, pas ce qu'il fait par l'intermédiaire des blocs suivants. Un bloc avec un fort terme négatif peut compenser un autre bloc.
- **Un modèle, une tâche.** Qwen3.5-0.8B en mode réflexion, sur des maths.
- **Infrastructure.** L'un de nos serveurs A100 de Colab calculait faux dans les noyaux Triton : une addition de vecteurs était fausse, et vLLM plantait sur un accès mémoire illégal. Le harnais teste désormais les calculs GPU avant tout passage.

## 9. Reproduire

[DÉCISION : dépôt public ou non ; dépôt Hugging Face du modèle issu de l'attribution.]

- Harnais et pipeline : `pipeline.py --config configs/qwen35_math.toml all` ; contrôle : `configs/qwen35_math_basic.toml` ; session avec `wsp branches` : `configs/qwen35_math_branches.toml`.
- Vérifications hors ligne : `tools/analysis/` (`offline_checks.py`, `restart_checks.py`, `wait_edit.py`, `mac_generate.py`).
- La modification issue de l'attribution est construite à partir des poids originaux par `tools/analysis/wait_edit.py build OUT 15,19,23 ĠWait`, et évaluée avec `pipeline.py --config configs/qwen35_math.toml eval-refs`.

## Références

- MIT CSAIL, *Sparks of Weight-Space Programming*, novembre 2026. https://rikiyat.github.io/blog/weight-space-programming/
- Modifications de Qwen3.5-0.8B dans l'espace des poids par Claude Mythos 5.1, Zenodo, doi:10.5281/zenodo.24036187 ; modèle : keyvan-ai/Mythos-WSP-Qwen3.5-0.8B (révision 4925d718).
- Qwen3.5-0.8B, révision 2fc0636.
- [À FAIRE : travaux liés à citer : attribution directe aux logits et *logit lens* ; vecteurs de pilotage (*activation addition*) ; les tokens « wait » comme signal de reprise (s1) ; Interpretable weight-space programming (arXiv 2611.18114) ; Weight-Space Micromachines (papail.io) ; Sketchpad (arXiv 2611.04434).]
