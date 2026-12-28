# Benchmarks

`benchmarks/tpp.py` é a única interface pública para geração, execução,
conversão e comparação. Os módulos de `benchmarks/_internal/` são detalhes de
implementação importáveis, não uma coleção de comandos independentes.

## Montar e executar um benchmark

`scripts/benchmark.sh` abre uma interface de terminal (stdlib, sem dependências)
que monta o comando por você: navegue com as setas, edite um campo com Enter
(seletor para opções finitas, texto para números e caminhos) e, ao terminar,
imprima, copie para a área de transferência ou execute o comando. Os últimos
valores e presets nomeados ficam em `benchmarks/workspace/tui-state.json`.

Nos campos numéricos só é possível digitar números e `+ - * / ** ( )`; o valor
pode ser uma expressão (`10 ** -7`, `1 / 100`, `(10 - 5) * 2 / 3`), com
pré-visualização do resultado, e um valor fora do intervalo do campo (por exemplo
negativo, exceto `-1` onde significa "sem limite") não é aceito. A expressão é
interpretada, nunca executada, com limite de tamanho para expoentes. `Delete` ou
`Backspace` sobre um campo apaga o valor e abre a edição; `Shift+Enter` faz o
mesmo nos terminais que o distinguem de Enter (kitty, WezTerm, Ghostty, iTerm2 com
CSI u, com `TPP_TUI_KITTY_KEYS=1`), e `Alt+Enter` funciona na maioria dos demais.
Se alguma tecla não responder, `scripts/benchmark.sh --debug-keys` mostra o que o
terminal envia.

O comando produzido é `python3 benchmarks/tpp.py bench --problem P [opções]`.
Há três problemas, executados pelos módulos já existentes:

| `--problem` | Executa | Instâncias |
|---|---|---|
| `fixed-order` | `run` (B&B de ordem fixa) | campanha `--campaign` |
| `free-order` | `free-order` (nosso solver e/ou Fekete) | campanha `--campaign` |
| `tspn` | `tspn-compare` (ciclo fechado, 558 casos de Fekete) | ZIP fixo da Fekete |

As opções comuns têm um único nome (`--time-limit`, `--oracle-calls`,
`--threads`, `--workers`, `--repetitions`, `--resume/--no-resume`, `--dry-run`,
etc.). Cada uma só vale para os problemas em que existe, e o padrão pode variar
por problema (por exemplo, 60 s no TSPN, o protocolo da campanha). Os limites de
tempo (`--time-limit`) e de chamadas ao oráculo (`--oracle-calls`) aceitam `-1` para
"sem limite". `bench --help`
lista tudo; ele é gerado do mesmo esquema (`_internal/run_spec.py`) que alimenta
a interface, então a ajuda não diverge do comportamento. `--no-resume` reinicia:
reexecuta (`--force`) em ordem fixa e livre e move a campanha TSPN para o lado.
Os subcomandos antigos continuam disponíveis.

### Rodar só alguns casos

Na ordem livre, `--cases LISTA` (campo "Cases" no `scripts/benchmark.sh`) executa apenas
os casos nomeados, numerados **a partir de 1**, como o `tpp.py live`, o `tpp.py stop` e o
resumo do relatório os mostram: `--cases 65,66,130-131`. Eles rodam **na ordem digitada** (`--cases 131,66` começa
pelo 131), sem repetições. A seleção não faz parte da
configuração da campanha: os resultados entram na execução compatível mais recente, então
uma rodada seguinte sem `--cases` ainda completa o resto. O `status` da rodada olha só
os casos escolhidos e o resumo avisa quando a última tentativa rodou um subconjunto
(`selected_cases` no `report.json`, índices a partir de 0). Para refazer o que não
terminou, também basta repetir o mesmo comando: a retomada já executa apenas os pares
solver/caso sem resultado válido. O TSPN e a ordem fixa não têm essa opção.

## Acompanhar uma execução longa

Enquanto uma instância roda, o solver de ordem livre e o TSPN (`tpp-ours`)
imprimem a cada `--progress-interval` segundos (padrão 60; 0 desliga; campo
"Progress report" no `scripts/benchmark.sh`) uma linha como

```text
[free case 1/2 tpp-ours] 00:00:06  LB 107.06  UB 136.957  gap 21.8%  calls 318,871  nodes 45,932  open 269,361 (growing)  time limit 43% used
```

Nela estão o tempo decorrido, o limite inferior (LB) e o superior (UB), o gap
relativo `(UB - LB) / UB`, as chamadas ao oráculo e os nós explorados, a fila
(`open`, com a tendência: crescendo, estável ou diminuindo) e a fração usada dos
limites de tempo e de chamadas. Com `--portfolio` as duas buscas são combinadas
(melhor LB e melhor UB). Quando o gap vem diminuindo, aparece também uma
estimativa de quando o gap-alvo seria atingido (supõe que o gap continue caindo no mesmo
ritmo). Medida contra 40 casos do Fekete que fecharam (1.197 reports, 100 s a 11,8 h), ela
subestima muito nos primeiros ~10% da execução, fica entre ½× e 2× do tempo restante em
80–90% dos reports entre 10% e 50%, e depois da metade tende a superestimar (mediana ~1,6–2×;
em casos isolados até 5×). Use-a como ordem de grandeza e ignore-a em casos que acabaram de
começar; LB, UB e a tendência da fila são os sinais mais confiáveis.

Para uma visão única de tudo (jobs, instâncias rodando e logs), use a tela interativa:

```bash
python3 benchmarks/tpp.py monitor          # curses; `--once` imprime o mesmo resumo como texto
```

Três abas (`Tab` ou `1`-`3`): **Jobs** (status e comando dos jobs `--detach`), **Instances**
(LB, UB, gap, chamadas e fila de cada instância; `s` interrompe só aquela) e **Logs** (saídas
de jobs, `solver.log`, `progress.jsonl`, do mais recente ao mais antigo). `Enter` abre o log da
linha (em Instances, só os reports daquela instância: hora, tempo, LB, UB, gap,
iterações/chamadas e a previsão de término `ETA ~tempo (dia hora)`; veja o aviso sobre a
precisão dela acima), acompanhando o final (`↑↓`/`PgUp`/`PgDn` rolam, `f` volta a acompanhar, `q` volta);
`c` escolhe os casos a mostrar em Instances (`131,558` ou `4-6`; vazio mostra todos); `s` interrompe o job ou a instância (com confirmação), `K` mata o job ou a instância (SIGINT em todos os processos descendentes, 8 s de espera para reportarem e depois SIGKILL em quem sobrou e no pai), `r` atualiza, `q` sai.

Os mesmos dados ficam em `live.json` (no diretório da execução: a campanha
TSPN, ou `results/EXECUÇÃO/`), reescrito de forma atômica a cada ~5 s. Ele não
depende do terminal que iniciou a execução: de qualquer outro terminal,

```bash
python3 benchmarks/tpp.py live            # tudo o que está rodando no workspace
python3 benchmarks/tpp.py live NOME       # só uma campanha
python3 benchmarks/tpp.py live --once     # imprime o estado atual e sai
python3 benchmarks/tpp.py live --case 131  # só o caso 131 (repetível; também em `monitor --case`)
```

o `live` imprime o estado de cada instância e **continua rodando**, mostrando
cada novo report assim que ele chega (Ctrl+C para sair), e avisa quando uma
execução termina. Snapshots deixados por processos que já não existem nesta máquina
(execução morta ou terminal fechado) são apagados, com uma linha avisando
quantos; `--include-gone` os mantém e mostra. Snapshots de outra máquina
(workspace compartilhado) nunca são apagados. Se o terminal for fechado, o shell costuma matar a
execução; para execuções longas, inicie-a em `tmux`/`screen` ou com `nohup`.

### Quando um solver é interrompido, morto ou fica sem memória

Cada report também é **anexado** a `results/EXECUÇÃO/progress.jsonl` (tempo, LB, UB,
gap, chamadas), que sobrevive a um terminal perdido, ao pai morto e ao fim da
execução: dá o histórico de convergência de cada caso. Além disso, o resultado parcial
vai para o relatório mesmo que o solver não termine:

| O que aconteceu | `status` da linha | O que fica registrado |
|---|---|---|
| `tpp.py stop` (SIGINT no tpp-ours, SIGTERM no Fekete) ou Ctrl+C | `interrupted` | incumbente (caminho), LB e UB |
| processo morto por sinal (SIGKILL, OOM killer) | `killed` | LB, UB, tempo e chamadas do último report; no Fekete também o último incumbente que ele havia gravado |
| acima do limite de memória (`--max-memory-gb`) | `memory_limit` | incumbente, LB e UB (o solver é parado, não morto) |

Esses casos contam como erro de solver (`completed_with_errors`) e a retomada os
refaz do zero, pois nenhum solver continua de um estado salvo; o parcial serve
para saber onde parou e estimar o tempo que faltava.

Para parar só algumas instâncias, sem encerrar a execução:

```bash
python3 benchmarks/tpp.py stop                # lista as instâncias em execução e seus pids
python3 benchmarks/tpp.py stop --case 130     # o número mostrado por `live` (free case 130/558)
python3 benchmarks/tpp.py stop --all
```

`--gurobi-feasibility-tol X` (campo "Gurobi FeasibilityTol", vazio por padrão) define o
`FeasibilityTol` do Gurobi (de 1e-9 a 1e-2) nas relaxações SOCP do Fekete. Vazio mantém o
padrão do Gurobi (1e-6), que é o que o código original usa. O valor vai para um
`gurobi.env` no diretório de trabalho de cada worker, sem alterar o solver. Mudá-lo cria uma
run separada. O `FEASIBILITY_TOLERANCE` do próprio Fekete (0,001) não é exposto: ele precisa
mudar junto com o `SPANNING_TOLERANCE` (0,0009) e foge da configuração original.

`--max-memory-gb N` (campo "Memory limit (GB)" no `scripts/benchmark.sh`) confere a
memória residente de cada solver a cada 5 s e o interrompe com SIGINT/SIGTERM
antes que o sistema o mate. O limite vale por instância, não pelo total. Para a
execução sobreviver ao terminal fechado ou a uma conexão SSH perdida, acrescente
`--detach` ao `tpp.py bench` (campo "Run detached" no `scripts/benchmark.sh`): a
rodada vira um job em segundo plano, nomeado `<problema>-<campanha>`, e a CLI imprime
seu ID. Acompanhe com `tpp.py jobs list`, `tpp.py jobs log ID --follow` e
`tpp.py live`; interrompa com `tpp.py jobs stop ID`. (`tpp.py jobs start --name X -- COMANDO`
continua disponível para outros comandos; `tmux` e `nohup` também servem.)

O `live` avisa quando uma instância deixa de reportar (uma chamada longa ao
oráculo ou um solver travado). O relatório só observa a busca: o resultado, as chamadas e
os nós são idênticos com ele ligado ou desligado (há teste C++ para isso). O
estado vem do laço do branch and bound, então uma única chamada muito longa
atrasa a próxima linha. Execuções iniciadas com um binário anterior a este
recurso não reportam nada. A ordem fixa (`run`) ainda não tem relatório periódico.

## Organização

- `tpp.py`: CLI estável; `python3 benchmarks/tpp.py --help` lista os comandos
  agrupados por tarefa;
- `_internal/`: implementação da CLI;
- `suites/`: corpora canônicos rastreados e suites derivadas ignoradas;
- `results-saved/`: resumos compactos e fixtures pequenos indispensáveis;
- `workspace/`: **todo** dado gerado localmente (ignorado pelo Git).

### Workspace

Tudo o que a CLI, o dashboard ou uma máquina remota produzem fica em um único
diretório, `benchmarks/workspace/` (ou `$TPP_WORKSPACE`, por exemplo um disco
de scratch com mais cota):

```text
workspace/
├── campaigns/<nome>/        conjuntos de instâncias com campaign.json e suas
│                            execuções em results/<execução>/ (ver abaixo)
├── campaigns/<nome>@<host>/ campanhas trazidas de outra máquina
├── runs/<nome>/             saídas de comandos sem campanha (suites, ablações,
│                            comparações)
├── experiments/<nome>/      investigações manuais: notas, logs, dados ad hoc
├── jobs/<id>/               execuções destacadas (job.json, output.log)
├── regions/                 extratos OpenStreetMap (.osm.pbf) e caches
└── history.jsonl            uma linha por comando executado
```

Dentro de uma campanha, **toda execução tem a própria pasta**
`results/<AAAAMMDD-HHMMSS-id>/`, qualquer que seja o problema: a ordem livre
guarda um único `report.json`; a ordem fixa guarda `run-index.csv` e os
`.csv`/`.md`/`.log`/`.done` de cada entrada; o TSPN guarda `config.json`,
`raw.jsonl`, os relatórios e os `shard-N/`. O tipo é dado pelo que a pasta
contém, não pelo caminho. Repetir um comando com as mesmas configurações
continua a execução mais recente (ordem fixa: se o que ela terminou usou as
mesmas configurações e o mesmo binário); configurações diferentes ou
`--no-resume` abrem uma pasta nova e nunca sobrescrevem a anterior.
`results/comparisons/` guarda comparações derivadas, não execuções. Campanhas
criadas antes (`results/free-order/<execução>/` e arquivos soltos em `results/`)
continuam sendo lidas; `python3 benchmarks/tpp.py workspace migrate-results
[--dry-run]` as move para o formato atual.

`campaign.json` registra `origin` (`cli`, `dashboard` ou `remote:<host>`).
Cada execução grava `run.json` com comando, máquina (host, CPU, memória,
carga), revisão Git e hashes de binários e entradas; retomadas acrescentam
tentativas. `python3 benchmarks/tpp.py ls` lista tudo com tipo, origem e
status. Checkouts antigos são migrados por
`python3 benchmarks/tpp.py workspace migrate` (`--dry-run` mostra o plano),
que deixa `benchmarks/campaigns` e `benchmarks/results` como links de
compatibilidade.

### Binários nativos

`python3 benchmarks/tpp.py build [FERRAMENTA...]` compila em `.build/tools/bin/`
(ou `.build/tools-gurobi/bin/`). Cada `src/main-*.cpp` é um alvo próprio
(`tpp-unordered`, `tpp-bnb-workload-benchmark`, `tpp-convex-…`; veja
`build --list`), então comandos diferentes nunca reconfiguram nem sobrescrevem o
binário uns dos outros, e builds concorrentes esperam um lock. `doctor` verifica
compilador, Eigen/Boost, Gurobi e ferramentas já compiladas.

## Outras máquinas (rede IME)

O hardware e o software do Mac, da dantzig e da armijo estão em [`machines.md`](machines.md);
`scripts/machine_specs.sh` gera a seção de uma máquina nova.

Localmente bastam `ssh` e `rsync`. A máquina remota precisa de Python 3.12+ com
`uv` (instalável em `~/.local/bin` sem root), CMake (vem da venv) e um
compilador C++23 (por exemplo `g++-14`). Eigen e Boost são usados só como
headers: sem pacotes do sistema, `--fetch-deps` baixa versões fixadas (com
SHA-256 conferido) para `.cache/deps` do checkout remoto. CGAL e GMP são
opcionais. Nada usa sudo.

```bash
python3 benchmarks/tpp.py remote push USUARIO@MAQUINA --campaign NOME
python3 benchmarks/tpp.py remote setup USUARIO@MAQUINA --fetch-deps
python3 benchmarks/tpp.py remote run USUARIO@MAQUINA -- \
  free-order NOME --threads-per-instance 8 --max-seconds 3600
python3 benchmarks/tpp.py remote jobs USUARIO@MAQUINA            # lista
python3 benchmarks/tpp.py remote jobs USUARIO@MAQUINA log ID -f  # acompanha
python3 benchmarks/tpp.py remote pull USUARIO@MAQUINA NOME
```

`push` envia os arquivos rastreados do working tree (inclusive alterações não
commitadas) e um carimbo `.tpp-source.json` com revisão, estado sujo e hash do
diff, que substitui o Git nos `run.json` remotos. `--with-external` inclui o
submódulo de Fekete. `--dir` e `--workspace` escolhem os diretórios remotos e
ficam lembrados em `workspace/remotes.json`. `run` inicia um job destacado:
ele sobrevive ao fim da sessão SSH; `jobs … stop ID` envia Ctrl+C, que os
runners tratam gravando checkpoint, e `--force` encerra. `pull` traz campanhas
e runs como `NOME@MAQUINA`, reescrevendo caminhos absolutos remotos, e o
dashboard as mostra junto das locais.

O mesmo mecanismo de jobs funciona localmente, para campanhas longas:
`python3 benchmarks/tpp.py jobs start -- run NOME --threads 8`.

## Ambiente próprio

Prepare uma vez, a partir da raiz do repositório:

```bash
python3 benchmarks/tpp.py setup
```

O comando usa `uv` para criar `benchmarks/.venv` com Python 3.12 e instalar as
versões fixadas em `benchmarks/uv.lock`: Shapely para validação independente,
Matplotlib e PyOsmium para geração/visualização, CMake para builds e Ruff para
verificação das ferramentas. Repetir o comando sincroniza o mesmo ambiente;
ele não compila nem executa solvers. `uv` é um pré-requisito preparado pelo
instalador geral `./scripts/install_dependencies.sh`.

Não é necessário ativar a venv: `python3 benchmarks/tpp.py COMANDO` seleciona
esse Python e coloca suas ferramentas no `PATH`. A CLI pede novo setup se o
lockfile ou manifesto mudar; não instala dependências durante uma campanha.
Ajuda e setup funcionam antes de preparar o ambiente. Use `setup --offline`
quando os pacotes já estiverem em cache, ou `setup --python /caminho/python`
para escolher outro intérprete compatível. Compilador, Eigen, Boost, OpenMP,
GMP e CGAL continuam sendo dependências nativas, preparadas separadamente.

O ambiente em `third_party/tspn-socg/.venv` fica restrito aos workers e ao
binding nativo de Fekete; não é necessário para executar os benchmarks
próprios com um binário já compilado. Os comandos externos aceitam
`--external-python` quando esse ambiente está em outro local.

## Instâncias locais de Paula

O importador considera exclusivamente os 235 arquivos de `npol-le-100`:
45 de `gtsplib` e 190 de `momlib`. Conserva coordenadas, regiões e ordem do arquivo,
e acrescenta `start == target` no centro da bbox global. É TPP com depot fixo;
os ótimos de ciclo livre publicados no paper não são ótimos de referência para
essa formulação. Pontos e segmentos usam um e dois vértices, respectivamente.
Polígonos não convexos são tratados pela decomposição existente, com peças
alternativas para a mesma região.

```bash
python3 benchmarks/tpp.py convert-paula paula-center
python3 benchmarks/tpp.py free-order-run \
  --suite benchmarks/workspace/campaigns/paula-center/inputs/paula-center.bin \
  --solver .build/tools/bin/tpp-unordered --seconds 30 --max-calls 1000000 \
  --output benchmarks/workspace/campaigns/paula-center/run.jsonl
python3 benchmarks/tpp.py verify-socp \
  --solver .build/tools/bin/tpp-unordered \
  --manifest benchmarks/workspace/campaigns/paula-center/paula-manifest.json \
  --output benchmarks/workspace/campaigns/paula-center/verification \
  --reference-python third_party/tspn-socg/.venv/bin/python
```

Para o TSPN, `tspn-proof` resolve cada instância, escreve uma prova de
`L <= OPT <= U` e a confere com o verificador independente (aritmética exata,
sem código do solver; ver `docs/algorithms/tspn-proof-verifier.md`). As provas
ficam em `workspace/experiments/NOME`, e repetir o comando com um limite maior
retoma só o que falta:

```bash
python3 benchmarks/tpp.py tspn-proof INSTANCIAS.zip --name NOME --prove-seconds 60 --workers 2
python3 benchmarks/tpp.py tspn-proof --name NOME --summary
```

Para comparar com o paper, que resolve o TSPN de ciclo livre, use as mesmas
regiões sem depósito em `tspn-benchmark --inputs` (JSON com `instances`, cada uma
com `name` e `polygons`); o modo ciclo aceita pontos e segmentos. Resumo da
campanha de 2026-10-06 em
[`results-saved/README.md`](results-saved/README.md#tspn-paula-cycle-2026-10-06).

O manifesto associa cada caso ao arquivo original e seu SHA-256, à bbox e aos
extremos adicionados. Os dados de terceiros e toda a campanha derivada devem
permanecer locais e ignorados, pois não há autorização de redistribuição.

### Campanha longa de TSPN nas instâncias da Paula

`tpp.py paula-campaign` (atalho `scripts/run_paula_campaign.sh`) roda, nas
regiões dos arquivos sem depósito (tour fechado, ordem livre), o protocolo da
tabela do apêndice do rascunho com o nosso solver: por padrão 10 execuções da
ILS por instância com sementes distintas (`--primal-ils-seed`), de até 1.200 s
cada, e depois 4 h de B&B (`lazy`, sem mergulhos) a partir do menor tour válido.
O padrão `--instances open` seleciona as 21 instâncias que nenhuma execução
certificou até 2026-10-09; `all` ou uma lista separada por vírgulas também
servem. Cada execução é um processo de uma thread, fixado num núcleo físico no
Linux; todo tour é validado contra as regiões originais. O relatório
(`report.md`/`report.json` na campanha) compara o melhor tour, a média e o tempo
até o melhor dela com a tabela do rascunho (`--reference`, opcional), e declara
formulação, tolerâncias, exatidão e limitações.

Numa máquina de laboratório, sem sudo:

```bash
rsync -a third_party/paula-tspn/ HOST:TouringPolygons/third_party/paula-tspn/   # a partir de quem tem os dados
scripts/run_paula_campaign.sh --detach
```

O atalho instala o `uv` em `~/.local/bin` se faltar, prepara `benchmarks/.venv`
(de onde vem o CMake), baixa os headers fixados de Eigen/Boost quando o sistema
não os tem e, se não houver GMP, compila o GMP fixado (com `make check`, e o m4
se preciso) em `.cache/deps` (também via `tpp.py build --fetch-gmp`). Em seguida
compila o solver, roda uma vez por build os testes do oráculo de ciclo e do
TSPN e inicia um job desanexado. Acompanhe com `tpp.py jobs log JOB --follow` e
`tpp.py live CAMPANHA`; `--report` reescreve e mostra o relatório; repetir o
comando retoma, refazendo só as execuções interrompidas. A campanha guarda um
protocolo fixo (só o número de sementes e o limite do B&B, `--bnb-seconds`,
podem mudar; cada linha registra o seu `seconds_limit`) e recusa misturar
binários diferentes sem `--allow-new-binary`. `--phases bnb --repeat-bnb` faz
mais uma tentativa de B&B por instância a partir do melhor tour (por exemplo
com outro prazo, `--workers` e `--frontier-mib`), e o relatório fica com o
maior limite inferior de todas as tentativas. Desde 2026-10-13, um B&B que
passa de `--frontier-mib` termina subárvores em profundidade em vez de
descartar nós: ele fecha ou chega ao prazo, nunca a `memory_limit`, e o limite
de memória só decide quanto da busca segue a ordem de melhor limite. Com o
incumbente ótimo os nós são os mesmos, e um limite pequeno é o mais rápido para
certificar (100i2500-708: 446 s com 128 MiB, 621 s sem limite). Uma
tentativa que não fecha tem um LB pior que o de uma fila sem limite no mesmo
tempo, mas o relatório usa o maior LB de todas
([detalhes](../docs/algorithms/unordered-tpp.md#orçamento-de-memória-da-fronteira-2026-10-09)).
Cada B&B grava um checkpoint em `checkpoints/INSTÂNCIA.ckpt` na campanha (a
cada 600 s e no fim), e uma tentativa seguinte (`--repeat-bnb`) retoma de lá;
o solver remove o arquivo quando o gap fecha. `--bnb-threads N` (só com
`--phases bnb`) dá N threads a cada B&B, que terminam subárvores em paralelo
depois do orçamento, e reserva N núcleos por execução (`--workers` passa a
valer núcleos ÷ N por padrão). Para execuções que dividem o tempo entre a ILS
e um B&B completando subárvores a partir do tour dela (que acha trocas longas
fora do alcance da ILS, como em 100i1000-410), use outra campanha com
`--ils-args "--primal-ils 0.5 --cycle-optimization lazy --lazy-oracles --dive-interval 0"`
e `--frontier-mib 128`: é outro protocolo, gravado no `protocol.json` dela.

A referência SOCP requer um Python com Gurobi licenciado e Shapely >= 2.1;
`--reference-python` seleciona esse ambiente, sem mudar as dependências do solver.
Executa 32 casos sintéticos e, com o manifesto, 12 subconjuntos determinísticos
de até três regiões. Seleciona regiões curtas e casos de menor custo de enumeração,
conservando o depot do caso original. **Esses subconjuntos não são as instâncias
completas.** `--subset-size 0` pede instâncias completas, sujeito ao limite de
20.000 folhas; a enumeração cresce com ordens e peças, não apenas com regiões.
Veja o [contrato e as tolerâncias](../docs/algorithms/unordered-tpp.md#referência-independente-socp).
`verification.json` registra resultados, status numérico da referência e as
validações independentes dos caminhos. Uma execução curta de `free-order-run`
pode terminar por tempo/chamadas; consulte `exact`, limites e `termination`.

## Mapa-múndi (TSPN com países)

`tpp.py world-countries` monta, a partir dos ZIPs admin-0 countries do Natural
Earth 5.1.1 (domínio público, `naciscdn.org/naturalearth/<escala>/cultural/`),
instâncias TSPN para `tspn-benchmark --inputs`: ciclo fechado, ordem livre, sem
ponto fixo. Cada país é a feição-sede da sua soberania (`ADMIN == SOVEREIGNT`,
sem as `Indeterminate`, como a Antártida), mais Palestina e Saara Ocidental;
Taiwan é unidade própria no ponto de vista padrão do Natural Earth;
dependências ficam fora. Cada país é **uma região com várias componentes e
furos** ([contrato](../docs/algorithms/tspn.md#holes-and-disconnected-regions)):
as partes de pelo menos 1000 km² (sempre a maior), as partes que ficam num furo
de outro país (enclaves, como Madha, de Omã, nos Emirados) e todos os furos das
partes mantidas. Países-ilha com menos de 5000 km² saem. A projeção é Equal
Earth (EPSG:8857), e cada parte é simplificada com seus furos por Douglas–Peucker
com topologia preservada (20 km por padrão), com a tolerância reduzida à metade
até que os anéis sejam simples e os furos fiquem estritamente dentro e
disjuntos. `--subsets continents`, `--subsets subregions` e `--subsets unions`
acrescentam uma instância por continente, por sub-região (campos `CONTINENT` e
`SUBREGION`) e pelas uniões Américas e Afro-Eurásia, cada uma com pelo menos
dois países, nas coordenadas do mapa inteiro. O tour minimiza o
comprimento euclidiano no plano da projeção, não o geodésico, e o mapa é
cortado no antimeridiano.

```bash
mkdir -p benchmarks/workspace/regions/natural-earth-5.1.1
curl -fL -o benchmarks/workspace/regions/natural-earth-5.1.1/ne_50m_admin_0_countries.zip https://naciscdn.org/naturalearth/50m/cultural/ne_50m_admin_0_countries.zip
python3 benchmarks/tpp.py world-countries benchmarks/workspace/regions/natural-earth-5.1.1/ne_50m_admin_0_countries.zip --output benchmarks/workspace/runs/world-countries/inputs --subsets continents --subsets subregions --subsets unions
python3 benchmarks/tpp.py tspn-benchmark --solver ours --inputs benchmarks/workspace/runs/world-countries/inputs/inputs.json --output benchmarks/workspace/runs/world-countries/tspn --seconds 60 --external-timeout 120 --repetitions 1 --relative-gap 1e-3 --max-calls -1 --cycle-optimization cache --cycle-optimization features --cycle-optimization root --cycle-optimization interval
python3 benchmarks/tpp.py world-countries benchmarks/workspace/regions/natural-earth-5.1.1/ne_50m_admin_0_countries.zip --output benchmarks/workspace/runs/world-countries/inputs --figure benchmarks/workspace/runs/world-countries/tspn
```

A conversão grava `inputs.json`, `polygons-<escala>.csv` (um país por linha:
partes, enclaves e furos mantidos, vértices, tolerância, reparo),
`holes-<escala>.csv` (um furo por instância: se o solver o preenche e que
regiões entram nele) e `manifest.json` (SHA-256 dos ZIPs e contagens por
instância). O solver preenche um furo assim que alguma outra região fica fora
dele (Lema do preenchimento, teste por caixas), então com três ou mais países
nenhum furo do mapa sobrevive, nem o de Lesoto; `--oracle-ablation
no-hole-removal` do `tspn-benchmark` os mantém, para comparação. `--figure`
desenha cada tour de uma execução sobre todas as feições da fonte.

## Campanha sintética

```bash
python3 benchmarks/tpp.py create smoke \
  --vertices 8 --polygons 20 --instances 100 --shape star
python3 benchmarks/tpp.py run smoke \
  --threads 8 --max-calls 1000000 --max-seconds 30 --timeout 3600
python3 benchmarks/tpp.py status smoke
```

A campanha fica em `benchmarks/workspace/campaigns/smoke/` com manifesto, entradas,
preview e resultados. Execuções concluídas são reutilizadas ao retomar.

Para gerar uma matriz baseada em OpenStreetMap:

```bash
python3 benchmarks/tpp.py generate-matrix sao-paulo \
  benchmarks/workspace/regions/sao-paulo.osm.pbf \
  --instances 100 --sample-size 40 --seed 42
```

## Suites algorítmicas

As suites `algorithm-dev-v1.bin` e `canonical-v1.bin` são derivadas do corpus
rastreado `suites/fekete-instances.bin`:

```bash
python3 benchmarks/tpp.py generate-suites
python3 benchmarks/tpp.py benchmark \
  --suite benchmarks/suites/algorithm-dev-v1.bin
```

Para reconstruir o corpus a partir do arquivo de instâncias fixado no submódulo:

```bash
python3 benchmarks/tpp.py convert-fekete
```

## Ordem livre

Uma campanha completa usa:

```bash
python3 benchmarks/tpp.py free-order NOME_DA_CAMPANHA --help
```

No laboratório, `python3 benchmarks/tpp.py free-compare` (atalho:
`scripts/run_comparison.sh`) prepara o ambiente e chama esta CLI para executar os
558 casos de Fekete et al. Selecione os solvers com `--solver tpp-ours`,
`--solver tpp-fekete` ou `--solver both` (padrão). A pasta da campanha depende
de `--threads-per-instance`, não de `--workers` nem do solver selecionado:
uma thread reutiliza `fekete-free-order-comparison-v1`, e outras contagens usam
pastas próprias, como `fekete-free-order-comparison-8threads`. `--campaign`
permite escolher outro nome. O script cria a pasta e o manifesto na primeira
execução; repetir a mesma configuração retoma os casos concluídos. No macOS,
se o CMake não reconhecer o AppleClang como compatível com C++23, o setup tenta
o LLVM do Homebrew. No Linux, tenta GCC
16/15/14 e Clang 20/19/18 instalados se o compilador padrão não passar a
verificação; variáveis `CC` e `CXX` definidas pelo usuário são respeitadas.

Para executar somente nosso solver com oito threads por instância, use:

```bash
python3 benchmarks/tpp.py free-compare --solver tpp-ours --threads-per-instance 8
```

Isso cria a campanha local
`benchmarks/workspace/campaigns/fekete-free-order-comparison-8threads/`. Esse modo não
prepara nem verifica Fekete ou a licença Gurobi; reutiliza os pacotes C++ já
baixados em `third_party/tspn-socg/.conan/release` para compilar nosso solver.
`--solver tpp-fekete` prepara e valida apenas Fekete e exige licença Gurobi;
`--solver both` prepara e executa os dois. O comando
`python3 benchmarks/tpp.py free-compare --setup-only --solver tpp-ours --threads-per-instance 8`
verifica apenas o setup necessário para nosso solver, sem começar os casos.
Falhas transitórias de download no setup do Fekete são repetidas até três vezes.

No Linux, `free-order` e `free-compare` fixam cada thread de solver num núcleo
físico próprio (`--cpu-affinity auto`, padrão; `off` desativa). Em CPUs híbridas
da Intel (como o i9-12900K da dantzig) os núcleos de performance vêm de
`/sys/devices/cpu_core/cpus`; cada processo fica preso aos dois hyperthreads do
seu núcleo, e os núcleos P menos carregados são usados primeiro. Não é possível
reservar núcleos contra outros usuários: o runner avisa no início se há menos
núcleos P que `workers × threads` (e sugere `--workers`) ou se alguns já estão
ocupados, avisa quando um caso precisa de um núcleo E, compartilhado ou ocupado,
e grava em cada linha `cpu_affinity` (CPUs, se eram P e a carga alheia medida
nelas durante o caso). O `summary.md` conta esses casos. Para ver a detecção e o
plano sem rodar nada: `python3 benchmarks/_internal/cpu_affinity.py WORKERS
[THREADS]`. No macOS a opção não tem efeito.

Para apenas criar a campanha dos 558 casos (sem compilar nem rodar nada), por exemplo
para usar `tpp.py free-order NOME --cases ...` diretamente, use
`python3 benchmarks/tpp.py free-compare --campaign-only [--campaign NOME]`.

O setup de Fekete inicializa o submódulo `third_party/tspn-socg` na revisão fixada
pelo repositório, prepara o ambiente Python 3.12+ dele e compila o binding C++. O fork
já contém as correções de compatibilidade (o header de `fmt` e as variantes racional e
double do oráculo TPP embutido). Qualquer alteração local no submódulo faz o setup parar
sem tocá-la; a única exceção é uma cópia numa revisão anterior cujas alterações já
reproduzem os arquivos da revisão fixada (como uma cópia antiga com os patches de
compatibilidade aplicados), que passa direto para a revisão fixada. Um fingerprint local (fontes do Fekete e do nosso C++ embutido, perfil Conan,
CMake e compilador) faz o setup pular a resolução Conan e a compilação quando nada
mudou. Nosso solver exige C++23, então o GCC 13 do Ubuntu 24.04 serve. Em máquinas
remotas, exporte `GUROBI_HOME` se o Gurobi não estiver no local padrão e rode
`python3 benchmarks/tpp.py free-compare --setup-only --solver tpp-fekete` antes da
primeira execução com o Fekete. `--build-jobs N` (ou `TPP_BUILD_JOBS`) controla a
compilação paralela.
`Ctrl+C` grava trajetórias incumbentes e limites
parciais disponíveis, marcando os casos ativos como `interrupted` para serem
reexecutados ao retomar. Durante o encerramento cooperativo, o runner informa
que aguarda a chamada geométrica ativa; um segundo `Ctrl+C` força o processo
nativo a parar e preserva os checkpoints concluídos.

Para comparar os dois solvers com oito threads dentro de cada instância, sem
executar instâncias diferentes em paralelo, a campanha aceita:

```bash
python3 benchmarks/tpp.py free-order fekete-instances \
  --solver tpp-ours --solver tpp-fekete --workers 1 --threads-per-instance 8 \
  --max-seconds 21600 --max-calls 10000000 \
  --absolute-gap 0 --relative-gap 0.000999000999000999 --eps 0.001 \
  --sampled-perimeter-initial --convex-initial-refinement --bidirectional-initial
```

Os casos pendentes entram em uma fila compartilhada: primeiro os casos do tpp-ours
em ordem de índice, depois os do tpp-fekete em ordem de índice. `--workers`
controla quantos casos dessa fila podem rodar ao mesmo tempo; quando um worker
termina um caso do tpp-ours, ele já pega o próximo do tpp-fekete, mesmo que
outro worker ainda esteja no tpp-ours. `--threads-per-instance` controla as
threads internas de cada caso. O pico é de até
`--workers × --threads-per-instance` threads de solver. Campanhas compatíveis
retomam os casos já registrados e guardam um único arquivo por execução,
`report.json`, em `benchmarks/workspace/campaigns/<nome>/results/<execução>/`.
Ele reúne a configuração, as linhas dos dois solvers e, nas do Fekete, a
telemetria completa do runner externo (`external`: iterações, ramificações,
chamadas e tempos SOCP...). A geometria não é copiada: as linhas guardam o hash
da instância e o `.bin` da campanha é a única cópia. O resumo comparativo é
calculado sob demanda por `python3 benchmarks/tpp.py report <campanha|execução>`.
Execuções feitas antes dessa mudança (com `external/*.csv`, `geometry/` e
`comparison.md`) continuam legíveis, e retomar uma delas importa o CSV antigo
apenas para as linhas que o relatório não tem.

O `status` do `report.json` diz como a campanha terminou, separado de como cada
solver foi: `completed` (todos os casos rodaram sem erro), `completed_with_errors`
(todos foram tentados, mas um solver falhou em alguns; `solver_errors` lista, por
solver, os casos e o primeiro erro, e a CLI sai com código 2), `interrupted`
(parada pelo usuário, retomável, código 130) e `failed` (a própria campanha
quebrou: exceção ou casos que nunca rodaram, código 1). Retomar reexecuta só os
casos com erro.

Se uma campanha falhar por problema no ambiente Python, a retomada reexecuta
as linhas com erro e preserva as execuções concluídas, incluindo resultados
parciais por limite de tempo. Para conservar os binários e seus hashes, use
diretamente `benchmarks/tpp.py free-order` com `--no-build` e os mesmos
parâmetros da campanha, em vez de repetir o setup dos solvers. Use
`python3 benchmarks/tpp.py`; a CLI seleciona a entrada da venv própria sem
resolver seu link para um executável versionado do Homebrew. Trajetórias
armazenadas sem validação são revalidadas na retomada;
isso não altera os caminhos nem os tempos registrados. Os ratios no resumo
exigem que ambos os solvers fechem o gap e que ambos os caminhos originais
passem na tolerância de validação independente registrada.

Para medir o efeito das threads, compare runs de uma thread e multithread dos
dois solvers. A análise pareia instâncias pelo SHA-256, grava `comparison.csv`,
`summary.md` e `manifest.json`, e resume speedups apenas quando ambos os runs
fecharam a tolerância. Os argumentos aceitam CSV, `report.json` ou diretório de
campanha; o diretório da campanha multithread pode ser usado enquanto a execução
ainda está em andamento (em execuções antigas, usa o CSV parcial do Fekete).

```bash
python3 benchmarks/tpp.py compare-threads \
  --ours-single benchmarks/workspace/runs/free-order-gap-6h/runs.csv \
  --ours-single-variant fekete_gap \
  --ours-multi benchmarks/workspace/campaigns/fekete-tpp_free_order/results/ID_DA_RUN \
  --fekete-single benchmarks/results-saved/fekete-comparison/fekete.csv \
  --fekete-multi benchmarks/workspace/campaigns/fekete-tpp_free_order/results/ID_DA_RUN \
  --output benchmarks/workspace/runs/thread-scaling/fekete
```

O speedup é `tempo(1 thread) / tempo(multithread)`. Diferenças detectáveis de
limite, gap e workers aparecem no relatório: uma comparação histórica com
configurações diferentes é indicativa, não uma medição causal do ganho de
threads.

Para executar diretamente uma suite binária:

```bash
python3 benchmarks/tpp.py free-order-run \
  --suite benchmarks/suites/algorithm-dev-v1.bin \
  --solver .build/tools/bin/tpp-unordered \
  --seconds 3 --max-calls 10000000 --workers 4 \
  --output benchmarks/workspace/runs/free-order-dev.jsonl
```

Para medir o custo de provar otimalidade quando o incumbente inicial já é bom,
`free-order-run` aceita `--initial-paths` com um CSV separado por `;` contendo
`case_index`, `sha256` e `path` (JSON de pontos). O hash de cada instância é
conferido antes de executar. Exemplo com os caminhos preservados da campanha alemã:

```bash
python3 benchmarks/tpp.py free-order-run \
  --suite benchmarks/results-saved/fekete-comparison/instances.bin \
  --initial-paths benchmarks/results-saved/fekete-comparison/ours.csv \
  --solver .build/tools/bin/tpp-unordered --seconds 21600 --max-calls 100000000 --workers 1 \
  --output benchmarks/workspace/runs/fekete-good-initial.jsonl
```

Repita sem `--initial-paths`, com os mesmos limites e máquina, gravando em outro
JSONL. O arquivo `ours.csv` é lido apenas nas colunas de identificação e caminho.

Os caminhos entram apenas como soluções factíveis iniciais. `exact` só é verdadeiro
quando o solver fecha o gap com os limites inferiores. Compare `profile.search_seconds` e
`calls` com uma rodada padrão sob a mesma configuração. O tempo de leitura do CSV,
validação do caminho, preparação da instância e processo não desaparece numa
aplicação real; por isso, a diferença entre rodadas é um limite otimista para o
ganho obtido ao melhorar a heurística. Os tempos dependem da máquina e da carga.

Para uma comparação pareada de binários próprios:

O solver de ordem livre aceita `--sequence-storage native|packed|deltas`.
Para isolar o cache de despacho exato do oráculo, compare duas variantes do
mesmo binário e adicione
`--solver-argument baseline=--no-oracle-dispatch-cache` somente à referência.
O candidato usa o cache por padrão. O perfil informa o tempo de despacho e
os acertos nas consultas de pares. Sem corte de tempo, caminhos, limites e
contagens de busca devem coincidir; ambos mantêm as mesmas tolerâncias.
O cache de vértices normalizados da proposta intervalar pode ser isolado com
`--solver-argument baseline=--no-oracle-interval-geometry-cache`;
`convex_proposal_preparation_seconds` registra essa preparação. Combine os
dois argumentos na referência para medir o efeito total dos caches, ou use
uma variante intermediária para separar suas contribuições.
`--no-prepared-visits` isola a preparação de geometria e o reaproveitamento
de contatos para o último caminho. Compare `visit_query_evaluations`,
`visit_query_cache_hits` e `search_visit_check_seconds` junto com a igualdade
de caminhos/limites/contagens. `--relocate-initial` e
`--interpolated-zero-dual` são opções experimentais independentes; a primeira
pode mudar a árvore e a segunda pode fortalecer limites. Nesses ensaios,
tempo sob um teto de chamadas não é tempo de conclusão: compare gap e status,
além do custo total e da heurística inicial.
Para isolar memória, compare esses modos com o mesmo binário usando
`--solver-argument LABEL=--sequence-storage --solver-argument LABEL=MODO`.
A CLI de ablação conserva o pico de RSS e os bytes de sequência retornados
pelo solver e mostra RSS máximo/mediano no resumo. Prefira `--workers 1`
para esse diagnóstico; resultados limitados por orçamento exigem comparar
também chamadas e limites, pois podem explorar quantidades diferentes de nós.

```bash
python3 benchmarks/tpp.py free-order-ablation \
  --suite benchmarks/suites/algorithm-dev-v1.bin \
  --solver baseline=.build/unordered-baseline/tpp \
  --solver candidate=.build/unordered-candidate/tpp \
  --seconds 3 --repeats 3 \
  --output benchmarks/workspace/runs/free-order-comparison.jsonl
```

Use `--resume` with the same command to reuse exact solver/case results and rerun
only pairs that did not finish with an optimality proof. The campaign metadata
must match the existing output; each resume keeps the latest row per pair and
prints a summary over all preserved results. `--cpu-affinity p-cores` fixa cada
processo do solver num núcleo de performance livre (Linux).

### Ganho por revisão (21/09 → 06/10)

`free-order-history` compila, via `git archive` e sem tocar no checkout, as 12
revisões listadas em `benchmarks/_internal/free_order_history.py` (de `bb1c44a`,
base da comparação `fekete-comparison`, até a `main` de 06/10). Em seguida roda
todas com `free-order-ablation` numa amostra estratificada de 36 casos (11–60
polígonos, 3 repetições, gap `UB ≤ 1,001·LB`, uma thread, variantes intercaladas,
cada solver num núcleo P fixo). Por fim escreve `summary.md`, que atribui o ganho
a cada etapa e o divide entre menos chamadas ao oráculo e chamadas mais baratas.
Na dantzig, a partir de um clone completo:

```bash
python3 benchmarks/tpp.py free-order-history --detach
```

Use `--plan` para ver revisões, casos e tempo estimado sem rodar nada, e
`--workers 1` para um único processo. Repetir o comando retoma a execução. Para
compilar no GCC/C++23, as revisões anteriores a 01/10 recebem duas edições só
de build, registradas em `plan.json`: o padrão C++26 passa a C++23, e os
inicializadores designados dos eventos de traço são postos na ordem de
declaração, como fez `7c6e29c`. Dados ficam em
`workspace/experiments/free-order-history/`.

Para comparar a tolerância atual do solver com a tolerância equivalente ao
critério de gap de Fekete (`UB <= 1.001 * LB`):

```bash
python3 benchmarks/tpp.py compare-gaps \
  --time-limit 1 --workers 8 --case 0
```

A campanha fica em `benchmarks/workspace/runs/free-order-gap-comparison/`. Ela guarda
checkpoints por instância e configuração em cada conclusão. Repetir o comando
retoma o trabalho; aumentar `--time-limit` reexecuta somente as instâncias que
ainda não fecharam o gap no limite anterior. Cada execução do solver usa uma
thread; `--workers` controla a concorrência entre instâncias. `runs.csv` contém
todas as tentativas, `comparison.csv` resume o resultado mais recente por caso,
e `summary.md` compara as duas configurações. Use `--output` para separar outras
campanhas ou suítes.

Os comandos `generate-free-order-canon`, `summarize-free-order` e
`free-order-metamorphic` cobrem, respectivamente, a campanha canônica, a
comparação pareada de resultados e os testes metamórficos.

## solver de Fekete et al.

O fork fixado em `third_party/tspn-socg` é uma dependência de comparação, não
um pacote do projeto. Prepare o ambiente dele conforme
[`docs/third-party.md`](../docs/third-party.md) e execute:

```bash
python3 benchmarks/tpp.py compare-external --help
python3 benchmarks/tpp.py compare-oracles --help
```

A campanha longa e retomável usa:

```bash
python3 benchmarks/tpp.py run-fekete --workers 8
```

Ela grava checkpoints em `benchmarks/workspace/runs/fekete-free-order-6h/`. No macOS,
uma execução não supervisionada pode ser iniciada com:

```bash
caffeinate -i python3 benchmarks/tpp.py run-fekete --workers 8
```

### Medições de referência: o Fekete original e o nosso (configurações A a E)

As comparações acima usam o nosso fork e um driver nativo próprio. Para a medição
definitiva do lado do Fekete, `fekete-paper` e `fekete-single-thread` rodam o código
**original e sem modificações**: o commit `5cd8450` de
[tubs-alg/TSPN-SoCG-2026](https://github.com/tubs-alg/TSPN-SoCG-2026), que é o `main` deles,
clonado em `.build/fekete-upstream/source`, separado do fork. O build segue o README
deles (`setup.py develop`, depois `pip install -e .`). O `setup.py` pede faixas de versão
ao Conan, que resolveria cada uma para a mais nova. Por isso, um lockfile, criado num
Conan isolado (`.build/fekete-upstream/conan`) e lido pelo próprio Conan como
`conan.lock`, fixa as versões que o artigo e o README citam:

- Boost 1.83 e CGAL 6.0.1, as do artigo;
- Gurobi 12.0.0, baixado pela própria receita deles;
- fmt 11.2.0, porque com o fmt 12 os bindings deles não compilam;
- os mínimos do README para o resto.

Esse arquivo fica fora do controle de versão do checkout; os arquivos versionados são
conferidos antes e depois do build. Da máquina só se usa a licença do Gurobi:
`~/gurobi.lic`, `GRB_LICENSE_FILE` ou uma `gurobi.lic` em `/opt/gurobi*`.

Cada execução chama `solve_annotated_instance` com os mesmos argumentos do script de
experimentos deles (`evaluation/rq4_scalability/01_run_solver.py`) e mede o tempo do
mesmo jeito: `time.time()` em volta da chamada, um processo por execução. Um teste
(`benchmarks/tests/test_fekete_reference.py`) compara a chamada com esse script. Antes de
medir, um problema de três quadrados inicia o Gurobi e verifica a licença, fora da
medição. Nos jobs do artigo, só a primeira instância de cada processo pagava isso.

| Comando | Configuração |
|---|---|
| `scripts/run_fekete_paper.sh [SEGUNDOS]` | **A**, a do artigo: raiz CHR (`OrderRoot`), uma execução por vez, com uma thread por CPU lógica dos núcleos de performance e presa a eles (16 na armijo e na dantzig). O artigo usou 24, todas as CPUs do Ryzen deles; `--threads N` escolhe outro número |
| `scripts/run_fekete_single_thread.sh [SEGUNDOS]` | **B**: uma thread, raízes CHR e LEFP, uma execução por núcleo de performance (fixada nele no Linux) |
| `scripts/run_ours_single_thread.sh [SEGUNDOS]` | **C**: o nosso `tpp-unordered` no protocolo da B, com as opções da comparação de 16/10 |
| `scripts/run_fekete_paper_lefp.sh [SEGUNDOS]` | **D**: como a A, com a raiz LEFP |
| `scripts/run_ours_threads.sh [SEGUNDOS]` | **E**: o nosso no protocolo da A (uma execução por vez, com as threads da A), com `--subtree-threads N --max-frontier-mib 1` |
| `python3 benchmarks/tpp.py ours-fekete-gap [SEGUNDOS]` | **F**: o nosso no protocolo da C, mas com o critério de parada do Fekete: `UB−LB ≤ eps·UB + eps` |

A configuração C usa os argumentos do `tspn-compare`: `--cycle`, gap `UB ≤ 1,001·LB`
(`--relative-gap` 0,001/1,001, `--absolute-gap 0`), factibilidade 1e-8 e
`cache,features,root,interval`. Esse critério é mais estrito que o do Fekete. O tempo é o
`seconds` do próprio solver. Na E, com várias threads, o nosso usa `--subtree-threads N --max-frontier-mib 1`. Com o limite
de 1 MiB, as threads passam logo a terminar subárvores em paralelo, numa busca que continua
completa. Num teste no Mac com 8 threads, as 4 instâncias mais demoradas ficaram de 2,5× a 4,3×
mais rápidas (3,6× na média geométrica), e 40 instâncias rápidas não mudaram. Já `--threads 8`,
que avalia os filhos de um nó em paralelo, foi 10% mais lento nas 15 mais demoradas.
O nosso roda sem teto de chamadas ao oráculo: como no Fekete, só o limite de tempo
encerra uma execução. As rodadas de 17 e 18/10 tinham um teto de 10⁸ chamadas, que só
o caso 189 atingiu. `ours-setup`, chamado pelo instalador, compila o solver e roda
os testes dele uma vez por build. O diretório da C leva o commit do nosso código, para que
uma rodada futura com código novo não se misture com esta.

Para repetir apenas o nosso lado com o critério do Fekete, a configuração F passa
`--absolute-gap 0.001 --relative-gap 0.001` ao solver e usa a mesma desigualdade
para classificar as execuções. Mantém uma thread por instância, três repetições
de 300 s, validação independente e os demais argumentos da C. Suas rodadas têm
prefixo `F-` e nunca retomam nem estendem as rodadas antigas da C.

`--reuse-build-from DIRETORIO` lê o `plan.json` de uma rodada anterior, confere
o SHA-256 do binário registrado e reutiliza esse executável sem recompilá-lo.
Se o binário foi sobrescrito ou removido, o comando para com erro. O novo plano
registra a proveniência original, o driver atual e os argumentos efetivamente
usados. Sem essa opção, o comando compila a versão atual como a C.

Na armijo, para reutilizar o binário da medição de referência:

```bash
python3 benchmarks/tpp.py ours-fekete-gap 300 \
  --reuse-build-from benchmarks/workspace/experiments/fekete-reference/C-ours-2467373-300s
```

Esse comando roda em segundo plano. Depois de terminar, repita com `900 --extend`
e o mesmo `--reuse-build-from`; se ainda houver casos abertos, use
`21600 --extend`. As extensões usam uma repetição e retomam apenas o que ficou
aberto na rodada F de 300 s. Para encadear as três etapas num script, passe
`--foreground` a cada chamada: sem isso, a primeira chamada apenas inicia o job.
Os resultados da F precisam ser recalculados antes de atualizar texto e figuras;
os números históricos de C continuam correspondendo ao critério estrito.

As configurações usam as 558 instâncias de `instances/instances_socg_simplified.zip`
do checkout original (as do Fekete com as anotações de ordem; o nosso lê os anéis externos,
e o arquivo não tem buracos), três repetições, `eps = 0.001` (os 0,1% do artigo) e 300 s
por padrão, o limite do artigo. Cada repetição tem sua ordem, sorteada com semente fixa.
Os tours dos dois solvers são validados de forma independente a 1e-7, fora da medição, e
cada linha registra os dois critérios de parada. Os comandos:

- rodam em segundo plano (`tpp.py jobs`) e sobrevivem ao fim da sessão SSH;
- retomam de onde pararam quando executados de novo;
- se outra configuração está rodando, esperam ela terminar, para que só uma use a
  máquina; podem ser disparados em sequência;
- avisam se há outros processos ocupando a CPU e registram a carga alheia em cada linha.

Executar o comando de novo enquanto ele roda mostra o andamento e como acompanhar o log.
`--plan` mostra o plano sem rodar nada. `--smoke` roda as seis menores instâncias uma
vez, em um diretório separado.

`--extend` dá mais tempo ao que não fechou, como o artigo do Fekete fez com 900 s nas
instâncias de 60 regiões. `scripts/run_fekete_single_thread.sh 900 --extend`:

- acha a rodada de 300 s da mesma configuração, feita com o mesmo build (na C, o mesmo
  binário, qualquer que seja o commit), e exige que ela esteja completa;
- roda com o novo limite cada instância e raiz que ficou aberta em alguma repetição;
- usa uma repetição, porque as três repetições de 300 s tiveram as mesmas contagens e tempos
  a menos de 1%;
- grava em `<rodada>-900s-unsolved`.

As outras execuções seguem valendo pela rodada de 300 s.

Na armijo, de 17 a 19/10, as rodadas de 300 s levaram 7,4 h (A), 3,3 h (B), 6 min (C),
7,1 h (D) e 15 min (E). Com `--extend 900`, foram 3,2 h (A, 16 execuções), 1,8 h (B, 64) e
15 min (C, o caso 189), e o caso 189 fechou em 1 h 29 min com `--extend 21600`. Cada
execução do Fekete gasta ainda uns 0,6 s fora da medição para iniciar o processo e o
Gurobi. Na dantzig, com núcleos mais lentos, espere um pouco mais. A primeira execução do
`install_dependencies.sh` compila Boost, GMP e MPFR e leva de 20 a 60 minutos. O resumo
dos resultados está em
[`results-saved`](results-saved/README.md#fekete-reference-armijo-2026-10-17).

Os resultados ficam em `workspace/experiments/fekete-reference/<A–E>-...-<SEGUNDOS>s/`. O nome
inclui o número de threads quando há mais de uma (`A-paper-16threads-300s`) e, nas do nosso
solver, o commit (`E-ours-<commit>-16threads-300s`). As máquinas estão descritas em [`machines.md`](machines.md).

- `plan.json`: configuração, chamada, máquina e build, com versões resolvidas,
  compilador, pacotes Python e licença (na C, commit, binário e argumentos);
- `runs.jsonl`: uma linha por execução, com a solução completa devolvida pelo solver
  (para o Fekete: trajetória, limites, gap, `is_optimal`, estatísticas), validação, tempo,
  CPU, memória máxima, núcleos e carga da máquina;
- `summary.md`: o resumo ao final.

Cada solver é julgado pelo próprio critério: "resolvida" é o `is_optimal` do Fekete,
`(UB−LB) ≤ eps·UB + eps`, e o `UB ≤ (1+eps)·LB` do nosso.

## Artigo 1 (CTPP)

O guia de reprodução do artigo, em inglês, está no [README principal](../README.md#reproducing-the-ctpp-paper):
a tag `ctpp-paper-3`, o comando, os requisitos, o tempo e de qual CSV e coluna vem cada
tabela. O resumo da rodada do artigo está em
[`results-saved/paper1-dantzig-a41ca11-2026-12-27`](results-saved/paper1-dantzig-a41ca11-2026-12-27).

```bash
python3 benchmarks/tpp.py paper1-experiments --profile ctpp --workers 8 --plan
python3 benchmarks/tpp.py paper1-experiments --profile ctpp --workers 8
python3 benchmarks/tpp.py jobs log paper1-experiments --follow
```

A lógica vive em `benchmarks/_internal/paper1_experiments.py` (etapas e perfis) e
`paper1_cycles.py` (as etapas de ciclos). O perfil `ctpp` roda exatamente o que o artigo
relata: `build`, `check`, `components`, `components-large`, `arithmetic`, `cycles`,
`cycles-tolerant`, `cycles-large`, `cycles-large-tolerant` e `summary`. As etapas da versão
estendida (`paths-fine`, `paths-rational`, `paths-proposals`, `paths-anchored` e
`cycles-constructions`) rodam com `--only`. Os outros perfis e etapas (`paper`, `notes-0912`,
`scaling`, o B&B, as capturas, `bound-grid` etc.) respondem a perguntas de rascunhos
anteriores e não alimentam o artigo submetido; `--help` lista todos.

Cada etapa grava `done.json` e é pulada ao rodar de novo; as que escrevem um arquivo por
caso retomam caso a caso. `--only ETAPA` e `--redo ETAPA` escolhem etapas, e `--smoke` roda
tudo em tamanhos pequenos. Os processos de medição rodam um por núcleo físico, presos a ele no
Linux. A saída fica em `workspace/experiments/paper1/<host>-<commit>/` (ou em `--output`); o
`summary` grava `summary.json`, `summary.md`, a pasta compacta `saved/` (o que vai para
`results-saved/`) e um `.tar.gz` das saídas.

`python3 benchmarks/tpp.py paper1-cycles` roda só os ciclos do primeiro conjunto (as 558
instâncias do Fekete, k ∈ {4, 8, 16, 32}) contra o Gurobi, fora da campanha; `--plan`,
`--smoke`, `--limit N` e `--seconds S` funcionam como acima.

## Artigo 2 (TSPN)

Todos os experimentos do artigo 2 (B&B para o TSPN com vizinhanças poligonais) numa só
revisão e numa só máquina, num comando que retoma de onde parou:

```bash
python3 benchmarks/tpp.py paper2-experiments --profile tspn --plan
python3 benchmarks/tpp.py paper2-experiments --profile tspn
python3 benchmarks/tpp.py jobs log paper2-experiments --follow
```

A lógica vive em `benchmarks/_internal/paper2_experiments.py` e reutiliza
`fekete_reference.py` (configurações A, B e C e o validador dos tours), `paula_campaign.py`,
`smoothed_instances.py`, `world_countries.py` e a captura e réplica do oráculo de
`paper1_experiments.py`. Etapas, na ordem: `build`, `check`, `fekete-ours` (C, 3 × 300 s,
900 s nas abertas e até 24 h nas que restarem), `fekete-theirs` (A sozinha e B, 3 × 300 s e
900 s nas abertas), `fekete-holes` (as 52 instâncias com buracos do arquivo sem
simplificação), `paula` (as 235 de Birgin e Ertel), `paula-long` (as abertas, via
`paula-campaign`), `sao-paulo` (sozinha, 8 threads), `smoothed`, `world`, `scaling`,
`ablation`, `oracle-gurobi` e `summary`; o docstring do módulo dá cada protocolo. O perfil
recusa uma árvore com mudanças não commitadas (`--smoke` aceita). `--plan` imprime as
execuções e o pior caso de cada etapa (todas no limite, conjuntos abertos como nas rodadas
anteriores) e o tempo das rodadas anteriores, quando conhecido. A saída fica em
`workspace/experiments/paper2/<host>-<commit>/`; o `summary` grava `summary.json`, os CSVs
por etapa e `saved/paper2-<host>-<commit>-<data>/` (o que vai para `results-saved/`, com um
rascunho da seção do README). As entradas da Paula e de São Paulo são locais: só agregados
e resultados por instância entram em `results-saved/`.

A comparação com a heurística de Gomes, Marques, de Magalhães e dos Santos (SBPO 2026) tem
um perfil próprio, `--profile gomes` (`build`, `gomes` e `summary`), que compila só o nosso solver e não precisa do Gurobi.
Ela baixa as 45 instâncias públicas deles (CC BY 4.0) para o workspace, numa revisão fixa, e
compara a nossa busca local iterada, com o limite de tempo deles e 10 sementes, com os custos
publicados no artigo. O B&B roda nas instâncias de até 60 polígonos.

## Preservação de resultados

Resultados e dados brutos novos permanecem locais e ignorados. Em
`results-saved/`, preserve somente um resumo curto com formulação, população e
seleção da amostra, orçamento/tolerâncias, métricas agregadas, status de gap e
exatidão, limitações e hashes/revisões mínimos para identificar a medição.
Não salve raws por repetição, cópias de polígonos, logs, builds ou patches de
experimentos. Entradas só ficam no Git quando forem fixtures pequenas exigidas
por testes ou ferramentas.

`results-saved/fekete-comparison/` mantém o corpus completo porque os CSVs e o
arquivo de instâncias alimentam o material SIICUSP. O fixture pequeno
`convex-cycle-gurobi-reference-2026-09-25/instances.json` é carregado pelos
testes e benchmarks de ciclo, e `free-order-dantzig-2026-10-06/per-case.csv`
guarda uma linha por caso da comparação mais recente. Todos os demais resultados
ficam em seções do índice `results-saved/README.md` (uma por tentativa, com
comparação, tolerâncias e limitações); pastas que teriam só um README não são
criadas.

## Interpretação

No benchmark não convexo, observe principalmente:

- chamadas ao solver convexo e nós explorados;
- diferença entre incumbente inicial e resultado final;
- motivo de término e gap final;
- tempo medido por caso e tempo de parede da campanha;
- tolerância e validação independente da trajetória.

“Ótimo” significa que o solver fechou o gap dentro da tolerância declarada.
Um caminho factível interrompido por tempo ou chamadas não deve ser rotulado
como ótimo. Tempos obtidos com números diferentes de workers ou sob contenção
não são comparações diretas de desempenho.

## Campanhas diagnósticas de TSPN

O subcomando `tspn-benchmark` adapta a instrumentação do TPP de ordem livre ao
**ciclo fechado sem extremos fixos**, comparando o B&B mantido com o SOCP de
Fekete. O benchmark de caminho com extremos fixos continua em `free-order-run`.
Os perfis abaixo usam o ZIP SOCG simplificado, classificação pelos metadados e
número efetivo de polígonos após simplificação. O ZIP contém 558 entradas;
360 é o número de instâncias alteradas pelo pré-processamento no artigo.

Execute na raiz do checkout desejado, sem outros benchmarks concorrentes:

```bash
python3 benchmarks/tpp.py tspn-benchmark --profile quick \
  --output benchmarks/workspace/runs/tspn-diagnostic-quick --resume

caffeinate -i python3 benchmarks/tpp.py tspn-benchmark --profile overnight \
  --output benchmarks/workspace/runs/tspn-diagnostic-overnight --resume
```

`caffeinate` é opcional e específico do macOS. A primeira execução compila em
`.build/tspn-comparison`, fora do submódulo, e usa as dependências e licença
Gurobi já instaladas. Em worktrees com submódulo vazio, localiza o checkout
primário automaticamente. Não instala dependências nem copia licenças.

| Perfil | Casos por estrato | Repetições | Limite nativo por execução | Teto de processo | Máximo de processos |
|---|---:|---:|---:|---:|---:|
| `quick` | 1 (até 12 casos) | 1 | 3 s | 10 s | 4 min |
| `overnight` | 8 (até 96 casos) | 2 | 60 s | 75 s | 8 h |

Para o **benchmark completo das 558 instâncias originais** na formulação TSPN
(tour fechado, ordem livre, sem ponto fixo) contra o SOCP de Fekete, use o
runner de campanha:

```bash
scripts/run_tspn_comparison.sh --seconds 60 --external-timeout 75 --repetitions 1
```

O script é um atalho para `python3 benchmarks/tpp.py tspn-compare`, que faz toda
a preparação: confere o SHA-256 do ZIP e a revisão fixada do submódulo, valida as
dependências Conan, escolhe o padrão C++ e compila uma vez. Depois executa
`tspn-benchmark --all --instances-zip …/instances_socg_simplified.zip --output
benchmarks/workspace/campaigns/NOME/results/<execução>` com os
`--cycle-optimization` padrão, e retoma registros concluídos ao repetir o
comando (continua a execução mais recente da campanha; `--no-resume` abre uma
nova pasta e mantém a anterior). Com `--workers N`, divide os casos em N shards (cada solve continua com
uma thread), executa-os em paralelo e funde `raw.jsonl`, configuração e
relatórios. `--setup-only` só verifica o ambiente e `--dry-run` mostra o plano. O `--all` desativa a
amostragem estratificada e os filtros de faixa de tamanho, selecionando as
558 entradas do ZIP sem substituição de reposição.

São 12 estratos: OSM/random/tessellation × 5–10/11–20/21–40/41–60 polígonos.
A seleção é uniforme sem reposição, com seed 20260930, anterior às medições.
O perfil rápido é um subconjunto do noturno. Os estratos são intercalados e
uma rodada cobre todos os casos antes de iniciar a próxima repetição. Assim,
uma interrupção não concentra a amostra em uma única classe. Os tetos da tabela
somam os limites firmes dos processos; **build, validação e relatórios ficam
fora desse teto**. Instâncias fáceis podem encerrar a campanha muito antes.
Não é uma campanha para provar otimalidade de todos os casos grandes.

Ambos os perfis selecionam `cache + features + root + interval`, uma thread por
solver e execução sequencial. `--portfolio` é opcional, acrescenta `memo` ao
preset e registra dois workers nativos contra um externo; mantenha esse ensaio
em outra pasta. `--seconds`, `--external-timeout`, `--per-stratum`,
`--repetitions`, `--seed` e `--instances-zip` permitem substituir o preset.
`--dry-run` mostra a seleção e o orçamento sem compilar ou executar solvers.

Cada execução concluída é persistida em `raw.jsonl`. Repetir **o mesmo comando**
com `--resume` pula registros existentes, inclusive timeouts já observados;
valida configuração, entradas e hashes dos executáveis, e não recompila.
Mudanças nos executáveis exigem uma nova execução (`--no-resume`). Ctrl-C preserva os
registros completos e gera relatórios parciais; uma gravação final truncada é
recuperada na retomada. Não execute duas campanhas simultâneas com o mesmo nome.

Os artefatos para análise são:

- `instances.json` e `config.json`: entradas, seed, população por estrato,
  formulação, tolerâncias, configuração, hashes de fontes e executáveis;
- `raw.jsonl` e `runs.csv`: trajetórias e métricas brutas; o CSV expõe todos os
  campos escalares e métricas derivadas, sem traços por nó de tamanho ilimitado;
- `summary.json/csv`, `strata.json/csv`, `analysis.md`: comparações por instância,
  classe/tamanho e diagnóstico de gargalos;
- `progress.json`: quantidade de registros concluídos e status.

As métricas incluem fases do solver, chamadas/nós, atualizações do incumbente,
qualidade inicial, gap final, decomposição, filas, podas, cache e contatos
reutilizados. A nova telemetria mede chamada máxima, histogramas de quantidade
**e tempo** e tempo das chamadas que usaram recuperação racional. Este último
inclui a chamada inteira, não apenas a recuperação. Novas execuções também
expõem `cycle_construction_seconds`, `cycle_certification_seconds` e
`cycle_rational_recovery_seconds`, exclusivos. A certificação inclui os testes
feitos durante a recuperação racional; a recuperação exclui esse custo.
Registros antigos sem esses campos não permitem reconstruir essa divisão.
Chamadas interrompidas cooperativamente entram nos contadores; processos
encerrados à força continuam censurados.

O adaptador Fekete registra `termination_reason` como `gap_criterion`,
`frontier_exhausted` ou `time_limit`, observando o fluxo do solver fixado.
`frontier_has_next` registra o estado final separadamente. Uma parada com gap
aberto e fronteira esgotada não é reclassificada como timeout. Registros antigos
sem motivo explícito permanecem `unknown`.

Speedups só usam casos em que todas as repetições dos dois solvers validam a
trajetória, fecham o gap solicitado e têm intervalos reportados compatíveis.
Timeouts de processo são censurados, não recebem um tempo fictício de solução;
limites nativos mantêm métricas e gap, quando o processo retorna. A razão
incumbente inicial/final mede melhoria, não garante aproximação enquanto o gap
estiver aberto. Os limites do baseline SOCP são numéricos. Mantemos gap relativo
comparável de 1e-6, factibilidade de 1e-8 e validação independente de 1e-7;
o benchmark não adiciona tolerância ao oráculo convexo certificado.

Para reconstruir relatórios sem executar solvers:

```bash
python3 benchmarks/tpp.py tspn-benchmark --report-only \
  --output benchmarks/workspace/runs/tspn-diagnostic-overnight
```

Envie a pasta da campanha para análise. Não é necessário enviar builds ou
arquivos de licença. Os resultados continuam locais e ignorados pelo Git.


### Captura e reprodução de chamadas caras

Para comparar alterações internas com trabalho fixo, use
`tspn-benchmark --solver ours --max-calls N` e um orçamento de tempo suficiente
para atingir esse limite. O padrão continua em 100 milhões de chamadas.
Um limite diferente do padrão é exclusivo de `--solver ours`, porque Fekete
não oferece o mesmo orçamento. Compare instâncias, opções, chamadas, nós,
limites e trajetórias entre os binários congelados. Um speedup para a mesma
busca parcial não equivale a um speedup até fechar o gap.

As opções experimentais `--cycle-optimization proposal-bound` e
`--cycle-optimization primal-starts` controlam, respectivamente, uma fase de
proposta certificada antes da recuperação completa e partidas adicionais da
heurística de incumbente. São independentes e desativadas por padrão: medir a
combinação também é necessário, pois um incumbente inicial melhor não garante
uma busca mais rápida. O oráculo mantém a certificação exata; a aceitação de um
intervalo parcial pelo B&B usa somente o contrato numérico já declarado.

Use uma lista focal de entradas locais, mantendo as opções da campanha:

```bash
python3 benchmarks/tpp.py tspn-benchmark \
  --inputs benchmarks/workspace/runs/focal-inputs.json \
  --output benchmarks/workspace/runs/focal-capture \
  --seconds 10 --external-timeout 15 --repetitions 1 \
  --cycle-optimization cache --cycle-optimization features \
  --cycle-optimization root --cycle-optimization interval --capture-oracles

python3 benchmarks/tpp.py cycle-replay \
  --capture benchmarks/workspace/runs/focal-capture/oracle-captures/000-0.jsonl \
  --min-seconds 0.01 --seconds 10 --repetitions 2 \
  --cache --features --interval --output benchmarks/workspace/runs/focal-replay
```

A captura grava e descarrega cada `begin` antes de entrar no oráculo e um
`end` com seus tempos e limites quando ele retorna. `--call-id ID` também
seleciona chamadas sem `end`, úteis depois de um timeout firme. Captura e
replay permanecem locais e ignorados. O I/O da captura não serve para medir
speedup; use execuções sem captura para comparar o B&B completo. O replay
reutiliza o adaptador C++ do B&B, incluindo propostas herdadas, corte e eventual
refinamento racional. Sua verificação independente fica fora do tempo medido.
Um orçamento de tempo esgotado preserva limites certificados e é reportado
como incompleto, nunca como ótimo.
