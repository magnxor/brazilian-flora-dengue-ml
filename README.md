# Flora brasileira contra a protease da Dengue: ML com validação anti-vazamento, GNN, ADMET, docking 3D e análogos

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![RDKit 2026.09](https://img.shields.io/badge/RDKit-2026.09.3-1f77b4)](https://www.rdkit.org/)
[![PyTorch 2.16](https://img.shields.io/badge/PyTorch-2.16-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![AutoDock Vina 1.2.5](https://img.shields.io/badge/AutoDock%20Vina-1.2.5-2a9d5c)](https://github.com/ccsb-scripps/AutoDock-Vina)
[![PoseBusters 0.6.5](https://img.shields.io/badge/PoseBusters-0.6.5-7b4fa3)](https://github.com/maabuu/posebusters)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Aviso:** tudo neste repositório é triagem computacional. Os resultados são hipóteses para testar em bancada, não validação clínica, e nenhuma molécula citada aqui foi sintetizada ou ensaiada neste projeto.

A pergunta é simples: entre as moléculas já catalogadas de plantas brasileiras (NuBBE_DB), quais têm mais chance de inibir a protease NS2B-NS3 do vírus da Dengue sem sinais fortes de toxicidade? O caminho até a resposta passa por cinco etapas, e em cada uma o protocolo foi montado para não inflar o resultado: validação separando famílias químicas, domínio de aplicabilidade, alertas de falso positivo (PAINS), dados experimentais de toxicidade quando existem, controle e benchmark do docking, e auditoria física das poses.

## Os achados em números

1. **O split aleatório infla a métrica.** No Random Forest, o PR-AUC da classificação cai de 0,686 (aleatório) para 0,594 (scaffold) e 0,547 (cluster Tanimoto). Na regressão de pIC50, o R² cai de 0,526 para 0,440 e 0,268.
2. **A GNN não ganhou dos modelos clássicos.** A GINE em PyTorch ficou em último lugar em PR-AUC nos três splits (0,604, 0,507 e 0,465), contra 0,686, 0,594 e 0,547 do Random Forest.
3. **A flora brasileira está longe do treino.** Das 1.740 moléculas isoladas de planta, 1.211 passam nos filtros básicos, mas só 61 ficam dentro do domínio de aplicabilidade. A mediana do Tanimoto máximo com o treino é 0,217.
4. **O ADMET mudou o ranking.** O Kaempferol, nº 1 da triagem por ML, tem AMES experimental = 1 (mutagênico) no TDC. A Isorhamnetin tem AMES experimental = 0.
5. **O docking serve como filtro, não como oráculo.** As 16 poses das candidatas passaram nas 22 checagens do PoseBusters, mas o benchmark com moléculas do ChEMBL separou ativos de inativos com ROC-AUC de apenas 0,635 (p unilateral = 0,065).
6. **Os análogos melhoraram pouco e de forma desigual.** Dos 50 análogos gerados, o melhor no docking foi a 3'-CF3 da 3,7,4'-tri-hidroxiflavona (−7,389 kcal/mol, contra −6,903 do parental). Nenhum análogo baixou o risco previsto de lesão hepática (DILI), que ficou entre 0,848 e 0,910.

---

## 1. Dados

### ChEMBL 37: protease NS2B-NS3 da Dengue

Dados baixados pela API oficial (`https://www.ebi.ac.uk/chembl/api/data/`). Foram consultados os alvos do organismo Dengue, e os registros de IC50/Ki da protease vieram de 6 deles:

| Alvo | Descrição no ChEMBL | Registros de protease (IC50/Ki em nM) |
|---|---|---|
| CHEMBL5980 | Genome polyprotein, dengue virus type 2 | 5.379 |
| CHEMBL5705863 | NS3 protease, dengue virus type 3 | 120 |
| CHEMBL5705864 | NS3 protease, dengue virus type 4 | 119 |
| CHEMBL5705862 | NS3 protease, dengue virus type 1 | 118 |
| CHEMBL3308998 | Genome polyprotein, dengue virus type 2 | 53 |
| CHEMBL3559678 | Genome polyprotein, dengue virus type 2 | 17 |

CHEMBL5980 é a poliproteína inteira e mistura ensaios de helicase, metiltransferase e enzima de capeamento, então os registros foram filtrados pela descrição do ensaio. Também saíram 5 ensaios em célula ou de interação proteína-proteína.

| Etapa | Quantidade |
|---|---|
| Registros brutos de todos os alvos Dengue | 17.713 |
| IC50 ou Ki em nM | 7.315 |
| Desses, da protease NS2B-NS3 | 5.806 |
| **Moléculas únicas após limpeza** | **3.070** |
| Moléculas com pIC50 exato (usadas na regressão) | 947 |
| Ativas (IC50 ≤ 10 µM, pIC50 ≥ 5,0) | 252 (8,2%) |

Limpeza com RDKit: remoção de sais (fica o maior fragmento), SMILES canônico e agrupamento de duplicatas pela mediana do pIC50. Medidas censuradas do tipo "IC50 > X" contam como inativas quando o limite é ≥ 10 µM; as 15 medidas "<" contam como ativas porque o limite é ≤ 10 µM.

### NuBBE_DB: moléculas de produtos naturais brasileiros

O portal original não respondeu a partir da máquina usada, então foi usado o dump JSON publicado no repositório [nubbeKG](https://github.com/chemnet-io/nubbeKG). Depois da padronização sobraram **2.445 estruturas únicas**, das quais **1.740 estão marcadas como isoladas de planta**.

### TDC: toxicidade e absorção

Quatro conjuntos do Therapeutics Data Commons, baixados dos arquivos oficiais no Harvard Dataverse: DILI (lesão hepática, 475 moléculas), AMES (mutagenicidade, 7.255), hERG (bloqueio do canal cardíaco, 639) e HIA_Hou (absorção intestinal, 578).

### Estrutura 3D

PDB [3U1I](https://www.rcsb.org/structure/3U1I): protease NS2B-NS3 do DENV-3 na conformação fechada, resolução 2,30 Å, com o peptídeo inibidor Bz-Nle-Lys-Arg-Arg-H ligado covalentemente à Ser135.

## 2. Auditoria anti-vazamento

Features: Morgan/ECFP4 (raio 2, 2048 bits) + 8 descritores (MW, LogP, TPSA, HBD, HBA, ligações rotacionáveis, anéis aromáticos, QED). Modelos: regressão logística (Ridge na regressão), Random Forest, LightGBM e MLP.

Validação cruzada de 5 folds com três divisões: aleatória; por esqueleto de Bemis-Murcko; e por cluster de Butina com corte de Tanimoto 0,6. Nas duas últimas, moléculas parecidas ficam do mesmo lado da divisão.

**Classificação (média dos 5 folds)**

| Split | Modelo | ROC-AUC | PR-AUC |
|---|---|---|---|
| Aleatório | Random Forest | 0,948 | 0,686 |
| Aleatório | LightGBM | 0,944 | 0,680 |
| Scaffold | Random Forest | 0,914 | 0,594 |
| Scaffold | LightGBM | 0,901 | 0,580 |
| Cluster Tanimoto | Random Forest | 0,906 | 0,547 |
| Cluster Tanimoto | LightGBM | 0,902 | 0,505 |

**Regressão de pIC50 (947 moléculas)**

| Split | Modelo | RMSE | R² |
|---|---|---|---|
| Aleatório | Random Forest | 0,411 | 0,526 |
| Scaffold | Random Forest | 0,443 | 0,440 |
| Cluster Tanimoto | Random Forest | 0,498 | 0,268 |
| Cluster Tanimoto | MLP | 0,695 | −0,473 |

Um classificador sem informação teria PR-AUC igual à fração de ativos, 0,082. A MLP não aprendeu a regressão (R² ≤ 0 em todos os splits) e ficou fora do ensemble de regressão. As tabelas completas, com desvio entre folds, estão em `results/validation_summary.csv`.

![Queda das métricas entre os splits](figures/fig1_vazamento_validacao.png)

## 3. GNN contra modelos clássicos

A GNN é uma MPNN do tipo GINE escrita em PyTorch puro: 3 camadas de mensagem, hidden 64, pooling médio + máximo, previsão de cada fold pela média de 3 seeds. Os splits são os mesmos do item 2, reconstruídos com a mesma seed e conferidos fold a fold.

| Split | Regressão logística | Random Forest | LightGBM | MLP | GINE |
|---|---|---|---|---|---|
| Aleatório | 0,649 | **0,686** | 0,680 | 0,643 | 0,604 |
| Scaffold | 0,571 | **0,594** | 0,580 | 0,574 | 0,507 |
| Cluster Tanimoto | 0,480 | **0,547** | 0,505 | 0,501 | 0,465 |

Valores de PR-AUC médio. Com 3.070 moléculas e 8,2% de ativos, a rede de grafo treinada do zero não superou fingerprint + modelo de árvore. Isso não diz que GNN é pior em geral; diz que, neste tamanho de base, ela não trouxe ganho.

![GNN contra modelos clássicos](figures/fig4_gnn_vs_classico.png)

## 4. Triagem da flora brasileira

O ensemble final de classificação tem 9 modelos (Random Forest, LightGBM e MLP, 3 seeds cada) treinados nas 3.070 moléculas. Para cada molécula do NuBBE foram calculados a probabilidade média, o desvio entre os modelos, o pIC50 previsto, o Tanimoto máximo com o treino, Lipinski, QED e alertas PAINS.

| Item | Quantidade |
|---|---|
| Estruturas do NuBBE avaliadas | 2.445 |
| Isoladas de planta | 1.740 |
| Plantas que passam nos filtros (sem PAINS, Lipinski ≤ 1, QED ≥ 0,4) | 1.211 |
| Dessas, dentro do domínio (Tanimoto ≥ 0,4) | 61 |
| Plantas com probabilidade ≥ 0,5 | 23 (14 com alerta PAINS) |
| Mediana do Tanimoto máximo das plantas com o treino | 0,217 |

| # | ID | Nome | Espécie | Prob. média | pIC50 previsto | QED | Tanimoto máx. |
|---|---|---|---|---|---|---|---|
| 1 | NB02319 | Kaempferol | *Pterogyne nitens* | 0,735 | 4,77 | 0,546 | 0,750 |
| 2 | NB01558 | Rhamnocitrin | *Aniba kappleri* | 0,334 | 4,46 | 0,672 | 0,545 |
| 3 | NB02320 | 3,7,4'-tri-hidroxiflavona | *Platymiscium praecox* | 0,184 | 4,74 | 0,632 | 0,452 |
| 4 | NB01478 | Isorhamnetin | *Strychnos pseudoquina* | 0,211 | 4,50 | 0,572 | 0,614 |
| 5 | NB02321 | 3,7-di-hidroxiflavona | *Platymiscium praecox* | 0,130 | 4,67 | 0,700 | 0,432 |
| 6 | NB02372 | Crisina | *Arrabidaea samydoides* | 0,197 | 4,45 | 0,700 | 0,432 |

A miricetina (NB02317) e a pinostrombina (NB01576) já estão no treino do ChEMBL e foram retiradas do ranking. O Kaempferol é a única candidata limpa com probabilidade acima de 0,5, mas o pIC50 previsto é 4,77, abaixo do corte de 5,0.

![Triagem da flora brasileira](figures/fig2_triagem_flora_brasileira.png)

![Estruturas das principais candidatas](figures/fig3_top_candidatas_2d.png)

## 5. Segurança: ADMET com dados do TDC

Cada endpoint foi validado com 5 folds por scaffold. O modelo final é a média de 3 seeds × (Random Forest, LightGBM).

| Endpoint | Moléculas | ROC-AUC (scaffold, ensemble) |
|---|---|---|
| DILI | 475 | 0,837 ± 0,057 |
| AMES | 7.255 | 0,866 ± 0,018 |
| hERG | 639 | 0,871 ± 0,035 |
| HIA_Hou | 578 | 0,966 ± 0,010 |

Das 1.740 plantas, 437 não têm alerta previsto e 431 têm só o alerta de DILI.

| Candidata | DILI | AMES | hERG | HIA |
|---|---|---|---|---|
| Kaempferol | 0,910 | 0,589 (experimental = 1) | 0,107 | 0,943 |
| Rhamnocitrin | 0,897 | 0,564 | 0,158 | 0,962 |
| 3,7,4'-tri-hidroxiflavona | 0,902 | 0,152 | 0,149 | 0,969 |
| Isorhamnetin | 0,888 | 0,292 (experimental = 0) | 0,155 | 0,915 |
| Crisina | 0,867 | 0,119 | 0,210 | 0,982 |

O dado experimental pesa mais que a previsão: 71 plantas estão no conjunto AMES do TDC, e entre elas o Kaempferol e a quercetina aparecem como mutagênicos, enquanto a Isorhamnetin, a apigenina e a luteolina aparecem como não mutagênicas. Por isso os parentais da etapa de análogos foram escolhidos entre os flavonoides sem sinal de mutagenicidade.

![Perfil ADMET das candidatas](figures/fig5_perfil_admet.png)

## 6. Docking 3D na protease NS2B-NS3

Protocolo: AutoDock Vina 1.2.5, receptor preparado com Meeko, caixa de 26 Å centrada no sítio ativo, com a tríade catalítica (His51, Asp75, Ser135 da cadeia B) dentro da caixa.

- **Redocking do ligante cocristalizado** (exhaustiveness 32): RMSD de 10,4 Å no modo 1 e 7,3 Å no melhor dos 9 modos. O ligante é um peptídeo com 27 ligações rotacionáveis, ligado covalentemente, e o docking não covalente com receptor rígido não reproduz essa pose. O controle falhou, e isso está registrado.
- **Benchmark com o ChEMBL**: 17 ativos e 30 inativos pareados por peso molecular. Mediana de −7,878 kcal/mol nos ativos e −7,242 nos inativos; ROC-AUC 0,635, p unilateral 0,065.
- **Candidatas brasileiras**: 15 candidatas + miricetina como controle natural, exhaustiveness 16. Todas as 16 poses passaram nas 22 checagens do PoseBusters (`config="dock"`).

| Molécula | Afinidade (kcal/mol) | Tríade a ≤ 4 Å |
|---|---|---|
| Miricetina (controle natural) | −7,447 | SER135 |
| Rhamnocitrin | −7,236 | HIS51, SER135 |
| Isorhamnetin | −7,030 | SER135 |
| Kaempferol | −6,966 | SER135 |
| 3,7,4'-tri-hidroxiflavona | −6,903 | HIS51, SER135 |
| Crisina | −6,780 | HIS51, ASP75 |

![Validação e ranking do docking](figures/fig6_docking_validacao_e_ranking.png)

![Interações no sítio ativo](figures/fig7_interacoes_sitio_ativo.png)

## 7. Otimização de análogos

Parentais: Isorhamnetin (NB01478), 3,7,4'-tri-hidroxiflavona (NB02320) e Crisina (NB02372).

**Geração.** Substituição de C–H do anel B por –F, –Cl, –CH3 e –OCH3 em todas as posições livres, e por –CF3, –CN e –NH2 numa posição representativa de cada parental; mais a metilação de uma hidroxila fenólica por vez. Saíram 66 estruturas; 16 eram duplicatas por simetria do anel B (2'/6' e 3'/5'), e ficaram **50 análogos únicos**, todos com SMILES canônico válido e nenhum com alerta PAINS. Dois deles já existem no NuBBE: a 4'-OCH3 da crisina é a acacetina (NB01770).

**Pontuação.** Todos foram pontuados com o mesmo ensemble de atividade do item 4 e os mesmos modelos ADMET do item 5. Os três parentais, re-pontuados, reproduziram exatamente os valores anteriores (diferença 0).

**Seleção do top 10.** Elegível: sem PAINS, AMES previsto < 0,5, hERG previsto < 0,5 e Lipinski ≤ 1 (44 dos 50). Pontuação de equilíbrio: média de três postos percentis entre os análogos, sendo atividade prevista, média dos postos de menor DILI, AMES e hERG, e QED.

| # | Análogo | Prob. atividade | QED | AMES | hERG | DILI | Vina (kcal/mol) | Parental | PoseBusters | Tríade a ≤ 4 Å |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Crisina 3'-CH3 | 0,389 | 0,711 | 0,162 | 0,441 | 0,870 | −7,030 | −6,780 | 22/22 | HIS51, SER135 |
| 2 | Crisina 3'-F | 0,308 | 0,714 | 0,186 | 0,478 | 0,882 | −6,839 | −6,780 | 22/22 | HIS51, SER135 |
| 3 | Crisina 3'-Cl | 0,228 | 0,718 | 0,136 | 0,426 | 0,888 | −6,761 | −6,780 | 22/22 | HIS51, SER135 |
| 4 | Crisina 4'-F | 0,221 | 0,714 | 0,125 | 0,391 | 0,884 | −6,721 | −6,780 | 22/22 | HIS51, SER135 |
| 6 | 3,7,4'-tri-hidroxiflavona 3'-CF3 | 0,397 | 0,631 | 0,188 | 0,282 | 0,874 | **−7,389** | −6,903 | 22/22 | HIS51, SER135 |
| 7 | Isorhamnetin 6'-CH3 | 0,613 | 0,570 | 0,415 | 0,143 | 0,884 | −7,002 | −7,030 | 22/22 | HIS51, ASP75 |
| 10 | 3,7,4'-tri-hidroxiflavona 3'-F | 0,348 | 0,640 | 0,209 | 0,176 | 0,900 | −7,146 | −6,903 | 22/22 | HIS51, SER135 |

Os três parentais foram re-docados com o mesmo protocolo e deram exatamente as afinidades do item 6. Cinco dos dez análogos tiveram afinidade melhor que o próprio parental. A leitura honesta: o ganho de afinidade é pequeno perto do erro típico de funções de pontuação de docking, a atividade prevista continua abaixo de 0,5 para quase todos (só a Isorhamnetin 6'-CH3 passa, com 0,613), e o DILI previsto não saiu da faixa alta. A metilação de hidroxila, pensada para reduzir alertas de polifenol, mudou o DILI previsto em no máximo 0,019 e derrubou a atividade prevista (mediana de 0,080 nos 9 análogos metilados).

![Otimização de análogos](figures/fig8_otimizacao_analogos.png)

## 8. Etapa 4: sítio alostérico (PDB 6MO0) com não-flavonoides e dinâmica molecular

As etapas anteriores miraram o sítio ativo, e o topo do ranking era dominado por flavonoides, que costumam trazer alertas de PAINS e catecol. Esta etapa muda o alvo para o bolso alostérico da NS2B-NS3 e restringe a busca a moléculas da flora brasileira que não são flavonoides.

### 8.1 Docking no sítio alostérico

**Receptor.** Entre 6MO0, 6MO1 e 6MO2, ficou o 6MO0 (DENV-2, cadeia A, 2,70 Å), que tem o inibidor alostérico não peptídico JVJ bem resolvido. A caixa de 24 × 24 × 24 Å foi centrada no JVJ. O bolso reúne resíduos como LYS1073, LYS1074, ASP1075, LEU1076, TRP1083, THR1120, VAL1147, GLY1148, LEU1149, GLY1151 e ILE1165.

**Controle.** No redocking do JVJ (exhaustiveness 32), a pose de melhor pontuação (−8,019 kcal/mol) ficou a 4,24 Å da pose cristalográfica. A pose mais próxima do cristal foi o modo 7, com 3,18 Å (−7,577 kcal/mol). As duas passam das 22 checagens do PoseBusters, mas nenhuma fica abaixo de 2 Å. O protocolo coloca o ligante no bolso, mas não reproduz a pose cristalográfica com precisão.

**Filtro.** Das 1.740 moléculas de planta do NuBBE_DB, 699 foram retiradas por serem flavonoides, chalconas, catecóis ou pirogalóis (SMARTS). Das 1.041 restantes, 288 passaram nos filtros de limpeza (PAINS, Lipinski, QED, AMES e hERG previstos, massa molecular). O docking com exhaustiveness 8 deu resultado para 281 delas, com mediana de −6,624 kcal/mol.

**Iscas.** Contra 20 moléculas do ChEMBL pareadas por massa molecular, a mediana do top 15 (−8,445 kcal/mol) ficou abaixo da mediana das iscas (−7,822 kcal/mol), com Mann-Whitney unilateral p = 0,0011. O JVJ redocado superou 75% das iscas. A separação existe, mas a diferença de medianas é de 0,6 kcal/mol.

| # | NuBBE | Molécula | Planta | Vina (kcal/mol) | QED | AMES | hERG | DILI | PoseBusters | Ligações H | Resíduos do bolso a ≤ 4 Å |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | NB02098 | 2α,3α-Dihydroxyandrostan-16-one 2β,19-hemiketal | *Trichilia claussenii* | −8,881 | 0,718 | 0,143 | 0,216 | 0,579 | 22/22 | 5 | 8 |
| 2 | NB01167 | 2β,3β-Diacetoxypregnan-16-one | *Trichilia claussenii* | −8,829 | 0,621 | 0,117 | 0,246 | 0,169 | 22/22 | 4 | 7 |
| 3 | NB00876 | 3-oxo-skimmiarepin | *Zanthoxylum petiolare* | −8,761 | 0,545 | 0,149 | 0,197 | 0,208 | 22/22 | 2 | 7 |
| 4 | NB01168 | 2α,3β-Diacetoxypregnan-16-one 2β,19-hemiketal | *Trichilia claussenii* | −8,760 | 0,626 | 0,169 | 0,242 | 0,301 | 22/22 | 5 | 8 |
| 5 | NB01165 | 2α,3β-Dihydroxypregnan-16-one 2β,19-hemiketal | *Trichilia claussenii* | −8,660 | 0,765 | 0,157 | 0,222 | 0,327 | 22/22 | 2 | 7 |

Afinidade com exhaustiveness 16. Quatro dos cinco são esteroides de *Trichilia claussenii*. O ensemble de atividade treinado com dados do sítio ativo dá probabilidade média entre 0,005 e 0,024 para esses cinco, e todos ficam fora do domínio de aplicabilidade (Tanimoto máximo com o treino entre 0,15 e 0,20). Esse modelo não foi treinado para inibidores alostéricos, então a probabilidade baixa não diz muito sobre o bolso alostérico; só mostra que não há apoio do modelo de ML para essas moléculas.

![Sítio alostérico e não-flavonoides](figures/fig9_sitio_alosterico_nao_flavonoides.png)

### 8.2 Dinâmica molecular em água explícita na GPU do Kaggle

Os dois primeiros do ranking, NB02098 e NB01167, foram simulados junto com o JVJ, que serve de controle. O kernel `magnomatth/dengue-allosteric-openmm-md` rodou no Kaggle em uma Tesla T4, com OpenMM 8.4 na plataforma CUDA. Cada complexo foi solvatado em água TIP3P com NaCl 0,15 M (33.408 átomos para o JVJ, 33.446 para o NB02098 e 33.445 para o NB01167). Campos de força: amber14 para a proteína, TIP3P para a água e OpenFF 2.1.0 (Sage) para os ligantes, com cargas AM1-BCC estimadas pelo modelo NAGL.

Protocolo: minimização, 100 ps de NVT e 200 ps de NPT de equilibração, depois 5 ns de produção a 300 K e 1 atm, passo de 2 fs, com 500 quadros salvos por complexo. A produção levou cerca de 2.830 a 2.850 s por complexo (152 ns/dia), e o kernel inteiro levou 9.188 s. A temperatura média na produção ficou entre 300,4 e 300,6 K.

| Complexo | RMSD Cα proteína (Å) | RMSD ligante (Å) | RMSD ligante, 2ª metade (Å) | Distância ligante–bolso (Å) | Quadros com ≥ 3 resíduos do bolso a ≤ 4 Å | Resíduos em contato (média) |
|---|---|---|---|---|---|---|
| JVJ (controle) | 1,936 ± 0,174 | 4,530 ± 1,042 | 4,190 ± 0,513 | 7,347 ± 0,948 | 99,0% | 4,81 |
| NB02098 | 1,986 ± 0,313 | 2,181 ± 1,310 | 2,909 ± 1,482 | 4,091 ± 0,683 | 90,0% | 5,32 |
| NB01167 | 1,738 ± 0,205 | 2,565 ± 0,456 | 2,522 ± 0,304 | 3,985 ± 0,496 | 100,0% | 6,44 |

A proteína ficou estável nos três complexos, com RMSD dos Cα perto de 2 Å.

O JVJ manteve contato com o bolso em 99% dos quadros, principalmente com LYS1074 (99%), ILE1165 (90%), THR1120 (87%) e LYS1073 (85%). O RMSD do ligante é mais alto (4,53 Å) e a distância ao centro do bolso também (7,35 Å), o que indica que ele se rearranjou dentro do bolso em relação à pose inicial sem sair dele.

O NB01167 foi o mais estável dos três: RMSD do ligante de 2,57 Å, sem tendência de alta (2,52 Å na segunda metade), e pelo menos 3 resíduos do bolso em contato em todos os quadros. Os contatos mais frequentes foram TRP1083 (99%), VAL1147 (93%), ILE1165 (89%) e GLY1148 (86%).

O NB02098 ficou firme nos primeiros 4 ns, mas mudou no último nanossegundo. O RMSD médio do ligante por nanossegundo foi 1,17, 1,53, 1,67 e 2,03 Å nos quatro primeiros, e 4,50 Å no quinto. No último nanossegundo, a média de resíduos do bolso em contato caiu para 2,53, e só 61% dos quadros desse trecho tiveram 3 ou mais. No fim da simulação (5,0 ns), o RMSD do ligante era 4,78 Å. Em 5 ns não dá para dizer se isso é uma saída do bolso ou uma reorientação passageira.

![Dinâmica molecular no sítio alostérico](figures/fig10_dinamica_molecular_alosterica.png)

Os arquivos salvos pela simulação trazem RMSD, distância ao bolso e contatos por resíduo, mas não a contagem de ligações de hidrogênio ao longo da trajetória. Por isso a retenção é medida por contatos a ≤ 4 Å. As trajetórias DCD foram lidas dentro do kernel e não vieram nos outputs baixados.

### Limitações da Etapa 4

- **Redocking do JVJ.** A melhor pose ficou a 4,24 Å do cristal, e a mais próxima, a 3,18 Å. As poses dos candidatos herdam essa incerteza.
- **Pontuação do docking.** A diferença entre o top 15 e as iscas é pequena (0,6 kcal/mol nas medianas), dentro da margem de erro comum das funções de pontuação.
- **Tempo e réplicas.** Uma réplica de 5 ns por complexo é curta para convergência e não estima energia livre de ligação. O comportamento do NB02098 no último nanossegundo mostra que 5 ns não bastam para concluir sobre a retenção dele.
- **Sem ligações de hidrogênio na trajetória.** Só há contatos por distância.
- **Sem bancada.** Nenhum destes não-flavonoides foi ensaiado contra a protease neste projeto.

## Limitações

- **Domínio de aplicabilidade.** A maioria das moléculas de planta é pouco parecida com o treino (mediana 0,217). Vários análogos do top 10 também ficaram com Tanimoto máximo abaixo de 0,4.
- **Probabilidades não calibradas.** Os classificadores usam peso de classe balanceado; a probabilidade serve para ranquear.
- **PAINS e polifenóis.** As maiores probabilidades da triagem são de estruturas com alerta PAINS, excluídas do ranking.
- **DILI.** O modelo prevê risco alto para quase todos os flavonoides avaliados, e não há dado experimental de DILI para essas moléculas no TDC.
- **Docking.** O redocking do peptídeo cocristalizado falhou, e o benchmark separou ativos de inativos de forma fraca. As afinidades servem para comparar poses e contatos, não para ordenar potência.
- **Sem bancada.** Nada foi testado experimentalmente.

## Próximos passos de bancada

1. Ensaio enzimático da protease NS2B-NS3 com a Isorhamnetin, a 3,7,4'-tri-hidroxiflavona, a Crisina e os análogos 3'-CF3 e 3'-F da tri-hidroxiflavona, com controle positivo conhecido.
2. Contraprova de PAINS: ensaio com detergente e na presença e ausência de agente redutor, para descartar falso positivo de flavonoide.
3. Teste de Ames para os análogos antes de qualquer estudo maior, já que o Kaempferol mostrou que a previsão sozinha não basta.
4. Dinâmica molecular mais longa, com réplicas, dos complexos alostéricos NB01167 e NB02098 (a Etapa 4 fez 5 ns com uma réplica), e dos complexos do sítio ativo com melhor pose.

## Como reproduzir

```bash
git clone https://github.com/magnxor/brazilian-flora-dengue-ml.git
cd brazilian-flora-dengue-ml

python3 -m venv .venv
.venv/bin/pip install -r requirements.txt          # para torch CPU: --extra-index-url https://download.pytorch.org/whl/cpu
python3 -m venv .venv_docking
.venv_docking/bin/pip install -r requirements-docking.txt
# binário do AutoDock Vina 1.2.5 (Linux x86_64) em .venv_docking/bin/vina:
curl -L -o .venv_docking/bin/vina https://github.com/ccsb-scripps/AutoDock-Vina/releases/download/v1.2.5/vina_1.2.5_linux_x86_64
chmod +x .venv_docking/bin/vina

.venv/bin/python 01_fetch_chembl_dengue.py      # ChEMBL -> data/chembl_dengue_clean.csv (data/raw não vem no repositório)
.venv/bin/python 02_fetch_nubbe.py              # NuBBE (nubbeKG) -> data/nubbe_clean.csv
.venv/bin/python 03_train_and_validate.py       # validação 5 folds x 3 splits
.venv/bin/python 04_screen_brazilian_plants.py  # ensemble e triagem
.venv/bin/python 05_make_figures.py             # figuras 1 a 3
.venv/bin/python 06_admet_tdc.py                # ADMET (data/tdc já incluído)
.venv/bin/python 07_gnn_benchmark.py            # GINE nos mesmos splits
.venv_docking/bin/python 08_docking_3d_dengue.py  # docking, PoseBusters, figuras 6 e 7
.venv/bin/python 09_figuras_admet_gnn.py        # figuras 4 e 5
.venv/bin/python 10_lead_optimization_analogs.py  # análogos; chama .venv_docking para o docking e gera a figura 8
```

Os dados processados em `data/*.csv` e `data/tdc/` estão versionados, então os scripts 03 a 10 rodam sem baixar nada. As seeds estão fixas (42 na validação e no docking; 0, 1 e 2 nos ensembles), mas pequenas diferenças podem aparecer entre versões de biblioteca ou número de threads.

## Arquivos

```
common.py                           padronização de estruturas e features
analogs_common.py                   geração e numeração dos análogos de flavonoide
analogs_report.py                   tabelas, resumo e figura 8 da Etapa 3
dock_analogs_helper.py              docking dos análogos (ambiente .venv_docking)
01_fetch_chembl_dengue.py ... 10_lead_optimization_analogs.py
data/                               dados processados (ChEMBL, NuBBE, TDC)
results/                            métricas, triagem, ADMET, GNN
results/docking/                    receptor, poses, benchmark e interações
results/analogs/                    analogs_all_scored.csv, analogs_top10_docked.csv, analogs_summary.json, poses
11_allosteric_docking_nonflavonoids.py  Etapa 4: docking no sítio alostérico 6MO0
kaggle_md/                          kernel Kaggle da dinâmica molecular (OpenMM, GPU)
12_figura_dinamica_molecular.py     figura 10 a partir de results/md/
results/allosteric/                 receptor 6MO0, triagem, iscas, auditoria e poses
results/md/                         RMSD, estado termodinâmico e resumo da dinâmica molecular
figures/fig1 ... fig10              gráficos
```

## Fontes e créditos

- ChEMBL 37, EMBL-EBI: <https://www.ebi.ac.uk/chembl/>
- NuBBE_DB, NuBBE/UNESP, via dump do nubbeKG: <https://github.com/chemnet-io/nubbeKG>
- Therapeutics Data Commons, Harvard Dataverse: <https://tdcommons.ai/>
- RCSB PDB 3U1I: <https://www.rcsb.org/structure/3U1I>
- RDKit, scikit-learn, LightGBM, PyTorch, AutoDock Vina, Meeko e PoseBusters.

Os dados mantêm as licenças das fontes originais. O código está sob licença MIT.

Autor: Mattheus Magno Santos Cunha.
