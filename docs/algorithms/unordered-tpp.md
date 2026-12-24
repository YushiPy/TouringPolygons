# TPP não convexo com ordem livre

Implementação: `packages/nonconvex-tpp/cpp/src/solvers/unordered.cpp`.
API: `tpp/nonconvex/unordered.h`.

O modo nativo opcional `--portfolio` executa duas buscas independentes com
incumbente compartilhado, orçamento global de chamadas e encerramento por prova
do gap. A implementação e o protocolo são comuns ao TPP e ao TSPN; veja
[portfólio cooperativo](tspn.md#cooperative-search-portfolio). `--threads` deve
permanecer em 1 nesse modo: o portfólio cria dois workers, um por estratégia.

A mesma busca também oferece ciclos sem extremos fixos pela API
`tpp_nonconvex_tspn_solve`. Formulação, limites cíclicos e contrato de exatidão
estão documentados em [TSPN](tspn.md).

## Escopo

Menor caminho euclidiano de um ponto fixo `start` a um ponto fixo `target`, visitando
cada região, sem ordem prescrita. Uma região pode ser um ponto (um vértice),
um segmento fechado e finito (dois vértices) ou um polígono simples de área positiva.
São permitidos polígonos não convexos,
interseções, contatos de borda, extremos no interior dos polígonos e `start == target`.
Polígonos com buracos e regiões desconexas entram por
`tpp_nonconvex_unordered_solve_regions` (e `--regions` na CLI); o contrato está em
[buracos e regiões desconexas](tspn.md#holes-and-disconnected-regions) e vale
igualmente para caminhos, com `start` e `target` contando como regiões-ponto na
remoção de buracos. As fronteiras não são obstáculos.
O pior caso continua exponencial.

Pontos e segmentos são regiões convexas de dimensão zero e um, sem espessamento
artificial. O fecho convexo conserva essas dimensões, e a verificação de visita
inclui os extremos finitos dos segmentos. Uma lista de três ou mais vértices
colineares continua inválida; represente-a explicitamente com dois extremos.
A API de ciclo livre (TSPN) aceita as mesmas regiões. Um tour passa por toda
região-ponto; girado para começar nela, é um caminho fechado de extremos
`start = target = p` pelas demais regiões, de mesmo comprimento, e todo caminho
assim é um tour. Por isso uma instância com ponto é resolvida exatamente por esta
busca de extremos (`cycle_point_anchor`, `--no-cycle-point-anchor` desliga).
Sem ponto, segmentos vão ao oráculo de ciclo convexo (veja
[convex-cycle.md](convex-cycle.md)).

Quando uma sequência contém pontos ou segmentos, o oráculo convexo usa a
construção direcional racional existente. Um ponto impõe um contato obrigatório.
Um segmento é um polígono de dois vértices, com as arestas a→b e b→a. Desde
20/11/2026 ele é localizado pelos seus cones e pseudo-arestas, como qualquer
polígono, com os raios memoizados. Antes, uma busca binária na derivada de
$D_{anterior}(z)+\|z-q\|$ ao longo do segmento refazia as fontes a cada
sondagem; ela fica só para comparação (`segment_derivative_locator`).
Numa ponta, as duas arestas saem na mesma direção w, e o ângulo interior é zero.
O cone normal da ponta é o semiplano oposto a w, então um caminho que chega na
direção d sai em toda direção u com u·w ≤ d·w. Se d não é paralela a w, um
lado reflete e os dois raios limitam esse arco, como em qualquer vértice. Se
d = +w, ou se a ponta é a própria fonte, o cone é a volta inteira
(`Vertex::full_turn`); se d = −w, é o raio d. Os testes comparam os dois
localizadores em 431 execuções (contatos idênticos, todos certificados pelo
certificado cíclico com s e t como regiões pontuais).
O clipping impõe a reta suporte **e** os limites dos extremos.
Nas entradas em binary64 (`tpp_convex_solve_binary_search_*`, linear,
Tan–Jiang), pontos e segmentos vão aos mapas direcionais: o solver disjunto
memoizado constrói cada cone a partir de duas arestas distintas (até 20/11 ele
ignorava um ponto e aceitava a reta inteira de um segmento).

Os contatos passam pelo certificado KKT cíclico existente, acrescentando
regiões singleton para `start` e `target`. A aresta de fechamento tem comprimento
constante, portanto a otimalidade desse ciclo implica a otimalidade do caminho
com extremos fixos. Somente `Optimal` permite usar o comprimento como limite
inferior; falha do certificado lança exceção. Os limites retornados são calculados
diretamente sobre o caminho, com arredondamento para fora. As estatísticas
identificam essa escolha como `lower_dimensional_region`.

As peças da decomposição de um polígono não convexo permanecem **alternativas de
uma única região**: basta visitar uma peça. O mesmo vale para uma região com
vários componentes ou com buracos: suas peças são as de todos os componentes
(a partição de cada polígono com buracos tem só vértices da entrada e cobre-o
exatamente), e o fecho convexo da união é a relaxação da raiz; ver
[buracos e regiões desconexas](tspn.md#holes-and-disconnected-regions).

Num polígono simples, toda peça é convexa em aritmética exata (2026-10-27). O
particionador segue o CGAL, cujas diagonais por vértices colineares deixavam
peças não convexas em seis polígonos de Paula (50pcb442, polígono 6, e cinco
do `npol-gt-100`). Agora, se alguma peça falha na verificação exata, a partição
é refeita só com diagonais próprias; ver
[`optimal-convex-partition`](../../packages/optimal-convex-partition/README.md#collinear-vertices).
Antes, o B&B usava o fecho dessas peças: o limite inferior continuava válido
(relaxação), e o tour, validado contra os polígonos originais. Dois polígonos
do corpus de Fekete não são simples (casos 552, polígono 24, e 554, polígono
49: um espinho de ~1e-13 com um cruzamento próprio). Nenhuma partição convexa
existe para eles, e a decomposição mantém o resultado do CGAL, cujo fecho
continua sendo uma relaxação válida.

### Referência independente SOCP

`benchmarks/tpp.py verify-socp` enumera todas as permutações de uma instância
pequena e todas as escolhas de peças convexas. Para cada escolha, modela
$p_i=\sum_v\lambda_{iv}v$, $\lambda_{iv}\ge0$, $\sum_v\lambda_{iv}=1$, e
$\|p_{i+1}-p_i\|_2\le d_i$, minimizando $\sum_i d_i$ com extremos fixos.
O mesmo modelo cobre pontos, segmentos e polígonos convexos. Polígonos não
convexos são triangulados independentemente por Shapely/GEOS; a união das
triangulações é verificada contra a região original. Não se usa o particionador
C++ nem seu oráculo para construir a referência.

A comparação exige status numérico ótimo em **todas** as folhas SOCP e valida
ambos os caminhos contra as regiões originais. O relatório registra tolerâncias
e modelos enumerados. O padrão compara objetivos com `2e-6 * (1 + objetivo)`;
Gurobi usa tolerância de factibilidade `1e-9` e de barreira QCP `1e-9`, com uma
segunda tentativa `1e-7` em caso de status não ótimo. Isso é verificação numérica
independente, não prova em aritmética exata. O certificado racional do C++ e o
critério global de gap descrito abaixo continuam definindo sua exatidão.

A implementação adapta as ideias de inserção do polígono mais distante e refinamento
preguiçoso do trabalho de Fekete, Kniep, Krupke e Perk, estudadas no checkout local
`third_party/tspn-socg`, principalmente `strategies/branching_strategy.cpp`.
O código foi implementado no nosso pacote, sem copiar o solver externo. Os extremos
permanecem fixos; uma sequência com `m` polígonos tem `m + 1` posições de inserção.
Não se usa simetria de reversão de tours para eliminar caminhos com extremos distintos.

## Árvore de busca

Um nó contém uma sequência parcial de identificadores. Cada identificador representa
seu fecho convexo ou uma peça específica da decomposição convexa existente no projeto.
A raiz tem sequência vazia e caminho reto entre os extremos.

1. Resolver a sequência convexa parcial e obter limites primal e dual.
2. Podar se o limite inferior não puder melhorar o incumbente além da tolerância.
3. Verificar o caminho contra **todos os polígonos originais**. Uma região pode ser
   visitada incidentalmente por um segmento, sem aparecer na sequência.
4. Escolher o polígono não visitado mais distante do caminho.
5. Se ele não estiver na sequência, inserir seu fecho em cada uma das `m + 1` posições.
6. Se estiver representado pelo fecho, substituí-lo por cada peça de sua decomposição.

A busca prioriza o menor limite inferior e faz uma descida pelo melhor filho em
cada expansão (`dive_interval = 1` por padrão), para obter incumbentes cedo.
`dive_interval = 0` desativa as descidas; a CLI aceita `--dive-interval N`.
O padrão usa uma thread. `--threads N` avalia até `N` filhos irmãos em paralelo
no oráculo convexo, dentro de uma única instância. Cada worker tem seu próprio
workspace; limites, incumbentes, fila e traço são atualizados depois que o lote
termina. O lote usa o incumbente disponível no início, então pode executar
chamadas que a execução serial dispensaria após uma melhora intermediária; isso
afeta trabalho e runtime, não a validade dos limites. `parallel_oracle_calls` e
`parallel_oracle_batches` mostram quando houve paralelismo efetivo. O contador
`calls` inclui todas as chamadas já lançadas, inclusive as que terminam após o
limite cooperativo de tempo.
A região OpenMP fica em uma função separada que não é expandida no chamador,
para que o caminho serial não inicialize o runtime de threads. Essa função só
é chamada quando há mais de um oráculo no lote; avaliação e propagação de
exceções mantêm o mesmo contrato.
Opcionalmente, `--detour-root` escolhe a primeira região pelo maior desvio
mínimo do caminho reto ao visitar seu fecho convexo; empates favorecem a maior
distância do caminho ao polígono original. A opção só muda a ordem da busca,
permanece desativada por padrão e não acrescenta uma condição de poda.
Depois que um filho melhora o incumbente, a busca compara novamente o limite
inferior dos irmãos ainda não avaliados com o novo corte e dispensa o oráculo
quando já é impossível melhorar. Isso é seguro porque cada limite inferior
permanece válido e o incumbente só diminui.
Se a candidata geométrica do oráculo convexo não fecha sua certificação, um
dual racional pode ainda provar que seu nó supera o corte atual. Nesse caso o
oráculo retorna sem executar o fallback racional completo; o contador
`oracle_dual_cutoff_prunes` registra essas ocorrências.
A solução inicial padrão usa vértices próximos, 2-opt e otimização dos contatos nas arestas.
Essas heurísticas só fornecem limites superiores. A decomposição é calculada sob demanda.
As opções experimentais `--sampled-perimeter-initial`, `--convex-initial-refinement`
e `--bidirectional-initial` ativam, respectivamente, candidatos adicionais espaçados
no perímetro, um solve convexo certificado para a ordem e as peças visitadas pela melhor
rota inicial, e uma segunda construção começando do alvo. A amostragem conserva os
vértices originais, aloca pontos pela razão entre perímetros e usa o mesmo orçamento de
trabalho do amostrador de ordem fixa (`TPP_APPROX_WORK_BUDGET`, padrão 1.000.000;
`TPP_APPROX_BUDGET_MODE=adaptive` ativa o fator adaptativo). Para ordem livre, o modelo
estima o trabalho por todos os pares de regiões. A rota sem amostragem também é mantida
como candidata, então a amostragem não piora o limite superior inicial.

O refinamento convexo atribui a cada contato da melhor rota uma peça fechada da
decomposição que contém esse contato e resolve a sequência completa com o oráculo
certificado. O resultado só substitui a rota se for mais curto e continuar cobrindo os
polígonos originais. Essa chamada consome o orçamento de chamadas e tem teto de tempo
igual ao menor entre 1 s, 10% do limite da instância e o tempo restante. A decomposição
feita nessa etapa fica em cache para a busca. As três opções são desativadas por padrão.

`--relocate-initial` / `relocate_initial_heuristic` acrescenta até quatro
varreduras de realocação à melhor candidata inicial. Remove um contato,
considera todas as posições de reinserção e minimiza o contato da mesma região
na nova posição com `best_contact`. A redução local seleciona a proposta;
o comprimento completo precisa diminuir antes de aceitar o movimento.
Uma varredura de contatos segue cada passe. O caminho final só substitui o
incumbente se for mais curto e sua cobertura for validada. Extremos do TPP e
fechamento do TSPN são preservados. O orçamento é o menor entre 100 ms e 5%
do tempo restante, verificado entre candidatos; não usa chamadas do oráculo.
A opção é experimental e
desativada por padrão. `initial_relocation_moves` conta os movimentos da
candidata aceita, e `initial_relocation_seconds` está incluído na heurística.

O refinamento geométrico padrão otimiza um contato por vez; ele não equivale a resolver
conjuntamente a sequência completa com o TPP convexo de ordem fixa.
Opcionalmente, `options.initial_path` fornece um caminho completo de `start` a
`target`, incluindo ambos os extremos. O solver valida a visita a todas as regiões,
substitui a heurística inicial e usa somente seu comprimento como limite superior.
Ele não recebe ordem, limite inferior ou informação de otimalidade desse caminho;
a árvore e o certificado continuam iguais. Um caminho inválido causa erro.

A árvore integra ordem e peças. Não chama um B&B não convexo completo para cada
permutação: reutiliza o solver convexo e a interface `decompose_polygon` existentes,
e combina as duas ramificações na mesma busca.

### Armazenamento das sequências da fronteira

`options.sequence_storage` / `--sequence-storage native|packed|deltas` altera
somente a representação das sequências retidas. Os oráculos e os irmãos em
avaliação usam vetores completos de índices `size_t`; a ordem de expansão,
os cortes, tolerâncias e certificados são os mesmos nos três modos. O padrão
é `packed`; `deltas` é experimental até uma comparação de tempo e RSS.

`packed` codifica cada par `(polígono, peça)` com índices de 8, 16, 32 ou
64 bits. A largura é escolhida uma vez por busca pelo número de polígonos e
pelo limite conservador de `vértices - 2` peças em uma partição por diagonais
de um polígono simples. Isso mantém a decomposição sob demanda. O maior valor
da largura é reservado para indicar o fecho convexo: índices reais nunca são
truncados e toda codificação verifica overflow. Até 255 polígonos e esse
limite de até 255 peças usam um byte por índice. Uma sequência com 30 entradas
ocupa 60 bytes de dados nesse caso, contra 480 em uma plataforma com `size_t`
de 64 bits; a redução de oito vezes vale para os dados da sequência.
Cabeçalhos dos nós, caminhos e caches continuam consumindo memória.
Na implementação arm64 atual, o wrapper das representações acrescenta oito
bytes ao cabeçalho do nó (208 para 216); os três modos usam esse mesmo wrapper.

`deltas` guarda uma referência à sequência ancestral e uma operação:
inserir um polígono em uma posição, ou atribuir uma peça a um polígono já
presente. Cada registro tem IDs e contagens de referências de 32 bits,
independentemente da largura dos índices geométricos. Com índices de oito
bits um registro ocupa 12 bytes. O registro conserva apenas a sequência,
sem reter o caminho ou outros campos de um nó ancestral. Ele é criado somente
para um filho que sobrevive aos cortes e será retido. Uma arena libera cadeias
sem donos de forma iterativa e reutiliza seus slots; sua capacidade alocada
permanece disponível até o fim da busca. Overflow dos IDs/contagens causa erro,
sem wraparound; a arena admite menos de `2^32` registros simultaneamente alocados.

A sequência é reconstruída uma vez ao retirar o nó, antes de chamar o
oráculo ou gerar irmãos. As operações são lidas da mais recente para a mais
antiga; cada inserção ocupa a posição correspondente entre os lugares ainda
vagos, e a atribuição de peça mais recente prevalece. Até 64 entradas, a
seleção usa uma máscara de bits; sequências maiores usam uma árvore Fenwick.
A raiz vazia do TPP ou a sequência inicial do TSPN preenche os lugares
restantes. A reconstrução custa `O(d + k log k + n)` para `d` operações,
`k` entradas e `n` polígonos, com scratch reutilizado. Em cada ramo do solver
há no máximo uma inserção e uma atribuição por polígono. O pai reconstruído
permanece vivo durante a geração dos irmãos, inclusive se uma chamada for
interrompida ou a busca devolver o nó à fila para refinamento.

Os modos compartilham a mesma implementação do B&B, incluindo DFS/BFS,
diving, avaliação paralela de irmãos e portfólio. Cada busca do portfólio
possui sua própria arena. A retirada da fila move os buffers, e uma posição
de inserção já podada não constrói sequência, salvo se o trace solicitar sua
descrição. A construção dos filhos reserva o tamanho final para evitar a
realocação após copiar o vetor do pai.

O JSON informa `sequence_storage`, `node_index_bits`,
`peak_sequence_storage_bytes`, `peak_frontier_node_bytes`,
`sequence_history_record_bytes`, `peak_sequence_records` e
`sequence_reconstructions`. Os bytes de sequência contabilizam buffers/arena
reservados, incluindo a capacidade livre para reutilização, sem cabeçalhos
inline, metadados do alocador, vetores temporários de irmãos, caminhos ou
caches dos oráculos. Os bytes de nós contabilizam os nós da fila (um `deque`
desde 2026-10-09), sem o índice de limites da DFS. No portfólio, os picos são somados e
constituem uma estimativa superior à ocupação simultânea dos dois workers.
`process_peak_rss_bytes` mede o pico do processo CLI em macOS/Linux, incluindo
caminhos, caches e demais alocações; zero indica métrica indisponível em outras
plataformas. Esses campos complementam, mas não substituem, a validação dos
limites e da trajetória retornada.

### Orçamento de memória da fronteira (2026-10-09)

Com o oráculo binary64, a fronteira de melhor limite cresce na mesma
proporção que a vazão. Em 100pr1002 (Paula, ciclo ancorado num ponto), 60 s
chegam a 4,2 M nós e ~3–3,8 GB de RSS, ~700 B por nó: o caminho do oráculo, as
features e o cabeçalho. Uma rodada de 600 s não caberia na memória, e oito
processos de 120 s já faziam um Mac de 24 GB usar swap. A rodada passava de
120 s para até 166 s, ao liberar uma fronteira paginada.

`options.max_frontier_bytes` / `--max-frontier-mib N` (padrão 4096; 0
desliga) limita a estimativa de bytes da fronteira de melhor limite: os nós
da fila, as capacidades dos vetores de cada nó com uma palavra do alocador
por bloco, e as sequências. A fila é um `deque`, que cresce por blocos. Um
vetor realocado convivia brevemente com a cópia, e o RSS chegava a ~1,8× o
limite (100pr1002, 1 GiB: 1,78 → 1,33 GB). Ao passar do limite, há dois
passos, na ordem `(bound, serial)`, por `nth_element`:

1. **Despir.** Todos os nós, menos o quarto de menor limite, perdem o caminho,
   o ponto de partida, as features e o dual. Isso só perde trabalho: um nó sem
   caminho é resolvido de novo quando sai da fila, como os filhos de `lazy`.
   O nó fica com o cabeçalho e a sequência, ~230 B contra ~550–800 B.
2. **Completar** (padrão desde 2026-10-13, `--frontier-overflow complete`):
   a fila para de crescer, e a busca termina subárvores em profundidade (ver
   abaixo). Nada se perde, e a busca continua completa.
   **Descartar** (`--frontier-overflow discard`, a política anterior, para
   comparação), só se a estimativa continuar acima de 3/4 do limite. A
   metade com os maiores limites sai da fila, e o menor limite descartado,
   `D`, vira um piso do limite inferior global: `LB = min(fronteira, D, ...)`.

O descarte continua válido. Toda completação representada por um nó descartado
custa ao menos o limite dele, que é pelo menos `D`. A busca abaixo do limite
fica inalterada, bit a bit. O piso só pesa se o LB alcançar `D` antes de o
incumbente cair até `D + gap`; se a fila esvaziar assim, a busca termina com
`memory_limit` (`UnorderedTppTermination::MemoryLimit`), que não é ótimo. A
DFS (`--search-strategy dfs-bfs`) não é limitada.

**Propostas compartilhadas e parada no piso (2026-10-12).** No ciclo, cada
filho recebia uma cópia dos contatos do pai (o ponto de partida do oráculo) e
das suas features, com o contato e a marca da posição nova: `O(m)` por filho e
`O(m²)` por expansão, que ficam na fila com os filhos de `lazy`. Agora os
irmãos compartilham uma cópia imutável (`ParentProposal`), e cada filho guarda
só o seu contato novo; o ponto de partida e as features são montados na
chamada, idênticos aos de antes. A memória das cópias compartilhadas entra no
orçamento uma vez por família, por um contador atômico. A busca fica idêntica
(mesmas chamadas, nós e limites em 6/6 instâncias de 100 regiões, `lazy` e
padrão, e na regressão SoCG de 48 casos), e a fronteira de `lazy` cai de
870–950 para 300–350 B por nó. Na política padrão, os nós da fila já estão
resolvidos e guardam o próprio caminho, e o nó cresce 8 B.

Também desde 2026-10-12, o caminho, as features e o dual de um nó são um
`CompactVector`: um ponteiro de 8 B, nulo enquanto vazio, como nos filhos de
`lazy` e nos nós despidos. O cabeçalho cai de 224 para 168 B e, na fila de
`lazy`, um nó de caminho ancorado num ponto vai de ~253 para ~197 B e um de
ciclo de ~340 para ~285 B (busca idêntica). Um nó resolvido da política padrão
cresce ~4%, pelo objeto de cada vetor alocado. Os filhos de ciclo reaproveitavam
o contato que a triagem de inserção já propôs para a sua lacuna (os mesmos
vizinhos e a mesma região; desde 2026-10-13 a chamada o recalcula, ver abaixo),
e a chamada do oráculo monta a sequência de regiões
num buffer por thread em vez de copiar os polígonos a cada vez. Com o cache
direto acima e a ordenação parcial da varredura, `lazy` sem mergulhos fica
1,33–1,36× mais rápido em ciclos de 100 regiões e 1,13–1,18× nos caminhos
ancorados (300 mil chamadas, um processo por vez, buscas idênticas), 1,06× no
corpus de caminhos (40/40 idênticos) e 1,04× no SoCG (48/48).

Com o descarte, a busca também para, com `memory_limit`, quando todo nó aberto
já tem limite pelo menos `D`: o LB global é então `D`, e nenhuma expansão pode
subi-lo. Antes ela continuava até o prazo ou até esvaziar a fila. Em 88pr439
(Armijo, 22 GiB), o LB congelou aos 7.200 s e a execução seguiu por mais uma
hora sem mudar.

Na primeira versão, que só descartava, `lazy` em 45ts225 (1,5 GiB, 120 s)
descartou metade da fila com `D` logo acima do resto. A busca esgotou os nós
mantidos em 44 s e parou aberta, com LB/UB 0,989, enquanto a base fecha em
56 s. Despindo primeiro, a mesma execução despe 1,15 M nós, não descarta
nenhum e fecha em 67 s. Em 100pr1002 com 1 GiB e 60 s, só descartando, 4
cortes tiraram 2,47 M nós, o RSS caiu de 3,8 para 1,3 GB, `D = 66404` ficou
muito acima do LB (60351), e o término voltou a ser 60,2 s. O JSON informa
`peak_frontier_bytes`, `frontier_strips`, `frontier_stripped_nodes`,
`frontier_trims`, `frontier_discarded_nodes` e `frontier_discarded_bound`,
este nas coordenadas de entrada, como diagnóstico, e também
`frontier_completions`, `frontier_completion_nodes` e `peak_completion_stack`.
Testes: `tpp-tspn-tests` resolve 12 instâncias com um orçamento de 1 byte. Ao
completar, com a política padrão e com `lazy`, a busca precisa fechar no ótimo
da busca sem orçamento, sem descartar nada. Ao descartar (a cada `push`), os
limites precisam cercar esse ótimo.

**Completar subárvores em vez de descartar (2026-10-13).** Na Armijo
(2026-10-13, 22 GiB), as 13 instâncias abertas da Paula congelaram no piso
`D` em 0,8–2,2 h, e o descarte jogou fora até 15 vezes os nós expandidos
(99d493: 1,69 bilhão descartados para 115 milhões expandidos). Toda essa
fila teria de ser resolvida para certificar, e o descarte a perdia.
Agora, com a estimativa acima do limite, `take()` tira o melhor nó da fila e
termina a sua subárvore em profundidade, na mesma pilha da DFS: até ela
esvaziar, todo nó sai dela e todo filho entra nela, com o melhor filho no
topo. Uma poda não reordena a pilha (como na DFS/BFS), então ela tem no
máximo profundidade × ramificação nós: 28–119 nas medições abaixo. Com espaço
de novo, a busca de melhor limite continua; a fila fica no limite. O LB global
é o mínimo da fila e da pilha, então continua um certificado, e a busca
termina com ótimo ou no prazo, nunca com `memory_limit`. Despir passa a rodar
só quando pode liberar um quarto do limite, porque a fila fica no limite e uma
passada por ela custa `O(N)`. Mergulhos não começam dentro de uma subárvore.

Com o incumbente ótimo, a busca de melhor limite e a de profundidade abrem os
mesmos nós (todos os de limite abaixo do corte), e só a ordem muda. Com
`lazy` a partir do melhor tour, 8 MiB fecham 50gil262 com os mesmos 2.425.412
nós da busca sem limite, em 54 s em vez de 63 s (RSS 14 contra 145 MiB), e
45ts225 com 3.889.590 nós contra 3.889.597, em 46 s em vez de 59 s (RSS 16
contra 788 MiB). Em 100i2500-708 (100 regiões, fechada na armijo em 1.319 s),
os mesmos 22.587.951 nós levam 621 s sem limite (RSS 4,8 GB), 515 s com 1 GiB
(1,2 GB) e 446 s com 128 MiB (170 MB). A pilha é pequena e quente no cache,
enquanto uma fila de milhões de nós custa faltas de cache em cada `pop_heap` e
na proposta do pai. Para certificar, um limite pequeno é o mais rápido.

O custo é o LB de uma execução que não termina. Enquanto a subárvore do melhor
nó está aberta, os irmãos rasos dela seguram o mínimo da pilha, e o LB sobe
uma subárvore inteira por vez, não um nó. Em 120 s, 75lin105 fica com gap
5,89% sem limite, 9,05% com 512 MiB e 11,57% com 128 MiB (100prb1173-10x10:
5,30%, 8,00%, 10,17%). Não há como evitar isso com memória limitada: subir o
LB exige fechar o nó de menor limite, e fechá-lo sem guardar os filhos exige
terminar a subárvore. Como cada LB de uma execução vale sozinho, uma campanha
reporta o maior LB entre as execuções (o do descarte, por exemplo) e usa a
completação para certificar.

O nó também encolheu de 168 para 96 B. Os campos que só nós resolvidos ou
opções usam (features, dual, comprimento relaxado, os dois campos do
aprendizado e o pai, que só o trace lê) ficam atrás de um ponteiro, nulo nos
filhos de `lazy`. Os índices de região, peça e posição têm 32 bits. O contato
novo de um filho de ciclo não é guardado: a chamada o recalcula com
`best_contact` entre os vizinhos da proposta do pai, a mesma conta da triagem
de inserção. A busca fica idêntica (6/6 instâncias de 100 regiões em `lazy`,
300 mil chamadas, 4/4 na política padrão, 48/48 no SoCG e 40/40 no corpus de
caminhos). Na fila de `lazy`, um nó de
caminho ancorado cai de ~197 para ~125 B e um de ciclo de ~250–300 para
~180–225 B; o RSS de 75lin105 com 1,5 M chamadas cai de 1,74 para 1,08 GB, e o
de 100prb1173-10x10 de 2,23 para 1,69 GB, no mesmo tempo. Na política padrão, um
caminho resolvido ganha ~24 B (o ponteiro e o comprimento relaxado). Com
`--sequence-storage deltas`, 75lin105 cai a 0,93 GB e 100prb1173-10x10 a 1,57
GB; a arena dos deltas agora entra na estimativa do limite (antes ficava de
fora).

**Threads de subárvore e checkpoints (2026-10-14).** Com
`options.subtree_threads` / `--subtree-threads N` (busca de melhor limite com
`--threads 1`, sem portfólio nem trace), quando a fronteira enche o limite a
busca a entrega a um conjunto compartilhado de sementes: os nós abertos, com a
sequência compactada e o limite. N threads rodam a mesma busca em modo de
trabalho. Uma thread com a pilha vazia tira a semente de menor limite e
termina a subárvore dela em profundidade, como acima. Quando alguma thread
espera e o conjunto está vazio, uma thread ocupada lhe dá o nó mais raso da
sua pilha (o do fundo). O incumbente passa pelo mesmo controle do portfólio, e
cada thread valida o tour que recebe. Durante a busca, o LB global é o mínimo
do conjunto, das pilhas e dos limites podados. Depois que as threads voltam,
os nós abertos são exatamente o conjunto restante mais a pilha de cada uma.
Com o incumbente ótimo, a busca abre os mesmos nós que a de uma thread.

`options.checkpoint_file` / `--checkpoint ARQUIVO`
(`--checkpoint-interval S`, padrão 600 s) grava, em binário, a impressão
digital da instância normalizada (FNV-1a das coordenadas, extremos e
topologia), a largura dos índices, o incumbente e o limite e a sequência
compactada de cada nó aberto. Desde o formato 2 (2026-10-27), grava também o
piso das subárvores podadas (o menor limite podado: cada thread o entrega com
a cópia da pilha) e os gaps absoluto e relativo. A gravação ocorre a cada S segundos durante a
fase das threads e no fim. O arquivo é removido quando o gap fecha. Numa gravação
periódica, novas retiradas do conjunto esperam até que cada thread em
execução copie a sua pilha no topo do seu laço, sem nó na mão. Assim, o
conjunto mais as cópias cobrem todo nó aberto; um nó doado nesse intervalo
pode aparecer duas vezes, o que só repete trabalho. A gravação final, depois
que as threads voltam, é exata. Uma busca que encontra o arquivo retoma dele,
com qualquer número de threads, sem a fase de melhor limite (uma ILS pedida
ainda roda antes). O incumbente salvo também vale como tour inicial. A
retomada restaura o piso e recusa um gap absoluto ou relativo menor que o
gravado: as subárvores podadas com o gap antigo não podem ser reabertas. Um
arquivo de outra instância, de outra largura de índices ou dos formatos 1 e 2 é
recusado. Com `--subtree-threads 1`, o checkpoint também passa por esse
caminho, com uma thread.

O formato 3 (2026-12-22) corrige dois defeitos do formato 2:

- *Falha de uma thread.* Uma thread que lançava uma exceção (por exemplo, falta
  de memória ao copiar a pilha para o próprio checkpoint) saía com a pilha
  vazia, e uma gravação feita antes do fim da execução perdia os seus nós. Agora
  a falha é marcada sob a trava, a gravação testa a marca depois da última
  espera e segura a trava até trocar o arquivo, e nenhuma gravação ocorre depois
  dela: fica o último arquivo bom. A troca é um `rename` de um temporário já
  levado ao disco (`fsync`).
- *Numeração das peças.* Uma sequência guarda índices de peças convexas. A
  impressão digital inclui agora a tolerância de viabilidade, a opção de
  preencher buracos e as regiões depois de preenchidas e com os vértices
  próximos fundidos. O arquivo traz também o hash das peças de cada região já
  decomposta, e a retomada decompõe as regiões citadas pelos nós abertos e
  confere. Qualquer diferença é recusada, assim como um arquivo danificado (há
  uma soma de verificação no fim).

Um arquivo do formato 2 não registra nada disso e não dá para distinguir um bom
de um ruim, por isso é recusado: recomece ou termine com o binário que o
gravou. O tour salvo também passou a ser lido depois das cópias das pilhas; lido
antes, podia ser pior que o incumbente que podou as subárvores, e a retomada
(correta) não fechava o gap.

O formato 1 não guardava o piso, e a retomada o recomeçava do UB. O efeito
numa execução retomada antes do formato 2 é limitado. Toda poda exige
`limite ≥ UB − gap(UB)`, com `gap(U) = absoluto + relativo·U`, e o UB só
desce; logo o piso perdido é pelo menos `UB_final − gap(UB_final)`. Se a
execução retomada não fechou, o seu LB está abaixo disso e vem de um nó
aberto: é o LB correto. Se fechou com o mesmo gap, o fechamento vale, e o LB
informado pode exceder o verdadeiro em no máximo `gap(UB_final)`. Só
apertar o gap na retomada dava um fechamento falso.

Em 50gil262 (32 MiB, Mac com outros programas abertos), 2, 4 e 8 threads fecham
com os mesmos 2.425.412 nós em 35,7, 19,3 e 10,8 s. Interrompida aos 20 s com 4
threads (402.454 nós) e retomada com 8, a busca fecha com mais 2.022.958 nós:
soma exata da busca sem interrupção. O JSON informa `subtree_threads`,
`subtree_seeds`, `subtree_donations`, `subtree_seconds`, `checkpoint_writes`,
`checkpoint_resumed`, `checkpoint_prior_nodes` e `checkpoint_prior_seconds`.
Testes: `tpp-tspn-tests` resolve 10 instâncias com orçamento de 1 byte (a
raiz é a única semente, e as outras threads vivem de doações) com 2 e 4
threads, na política padrão e com `lazy`, e confere o ótimo da busca sem
orçamento. Cada uma é também cortada em 1/3 das chamadas da referência com um
checkpoint e retomada com 3 threads: precisa fechar no mesmo ótimo e remover o
arquivo. O mesmo binário injeta falhas em cada ponto em que uma thread tem nós
fora do estado compartilhado, e no meio da gravação, e confere que o arquivo não
muda e que a retomada fecha no ótimo; confere também as recusas acima. Sob ThreadSanitizer, o solver com 4 threads e checkpoints a cada 2 s
em 50gil262 não tem relatos; os do binário de testes vêm todos do runtime do
OpenMP, que não é instrumentado.

Deltas podem perder em tempo ou mesmo em memória quando muitos ancestrais
distintos permanecem vivos. Compare os três modos com o mesmo binário,
gap, orçamento e política, preferindo um processo por vez para diagnosticar
RSS e runtime. Não atribua aos deltas o ganho já obtido pela compactação.

Duas podas geométricas rejeitadas e seus fixtures de regressão estão documentados
em [`unordered-pruning-counterexamples.md`](unordered-pruning-counterexamples.md).

### Por que a ramificação é completa

Considere uma solução de um nó e escolha uma ocorrência de visita de cada região
já representada. A visita de um novo polígono ocorre em alguma posição entre essas
ocorrências, incluindo antes da primeira e depois da última. A união dos filhos por
inserção contém todas essas possibilidades. Quando um fecho é refinado, qualquer
visita ao polígono original pertence a pelo menos uma peça da decomposição.

Substituir uma região por seu fecho e omitir regiões relaxa o problema. Portanto,
o ótimo da sequência parcial limita inferiormente qualquer extensão do nó. Se o
caminho parcial já visita todos os polígonos originais, ele também é um incumbente
global. Em cada ramo há no máximo uma inserção e um refinamento por polígono.

## Consultas de visita preparadas

### Ablações adicionais de runtime

Geometria por referência e cache por segmento são ativados por padrão. As
demais opções abaixo são experimentais e desativadas. Não mudam os gaps, a
geometria de entrada ou o critério de factibilidade. As flags
`--no-borrow-oracle-geometry` e `--no-segment-visit-cache` isolam os dois ganhos.

- `--borrow-oracle-geometry` / `oracle_borrow_geometry` conserva handles
  imutáveis durante cada chamada e usa referências aos polígonos racionais
  preparados, dispensando a cópia de seus vértices. A limpeza do cache não
  invalida esses handles. As versões binárias ainda usam o buffer existente.
- `--segment-visit-cache` / `segment_visit_cache` reutiliza consultas de
  segmentos exatamente iguais contra polígonos originais preparados. A chave
  contém todos os bits dos quatro valores dos extremos, mantendo sua direção.
  A redução mantém a ordem dos segmentos e compara distâncias quadráticas,
  preservando empates e a primeira posição de visita. O cache é local à busca,
  exige geometria preparada imutável e é invalidado quando muda a identidade
  do polígono ou a tolerância. Desde 2026-10-12 é uma tabela de mapeamento
  direto, com uma posição por par (segmento, polígono) e cerca de 64 posições
  por região (1.024 a 32.768, 80 B cada), alocada uma vez por busca: um par que
  colide sobrescreve a posição. Antes, cada segmento novo alocava e zerava um
  vetor com uma posição por região, e a tabela inteira era esvaziada ao encher;
  em 100i2500-708 o acerto passa de 12% a 43%, e em 88pr439 de 32% a 76%.
  `--no-prepared-visits` também desativa esse cache. `segment_visit_queries`
  e `segment_visit_hits` contam consultas até o término da fase de busca.
- `--lazy-oracles` / `lazy_oracles` conserva filhos com seus limites de
  inserção/pai e resolve sua sequência apenas quando o filho é retirado da
  fronteira. Filhos sem caminho continuam participando do lower bound global;
  interrupções preservam seus limites. A política pode economizar chamadas e
  caminhos retidos, mas também ampliar a fronteira e enfraquecer sua prioridade.
- `--bound-first` / `oracle_bound_first` tenta o corte dual racional de uma
  candidata já materializada antes do certificado KKT completo. O filtro
  flutuante só seleciona a tentativa; apenas o dual factível racional causa
  poda. O retorno conserva os contatos factíveis e os limites dirigidos.
- `--path-dual-reuse` / `path_dual_reuse` constrói vetores factíveis no disco
  a partir do caminho do pai e reutiliza-os nos suportes dos filhos. Elos zero
  podem conservar a direção herdada. Normas e suportes são avaliados em
  racional e o limite é arredondado para baixo. Esta proposta não retém o
  testemunho ótimo da propagação de discos/cones: seu custo e sua força são
  hipóteses a medir, não uma garantia de ganho.
- `--path-certificate-dual` / `path_certificate_dual` conserva vetores binários
  factíveis já propostos pelo certificado intervalar, somente quando existem
  elos nulos ou curtos. A proximidade seleciona uma proposta; não identifica
  contatos nem autoriza uma poda. Cada vetor exportado passa por uma prova
  intervalar de norma no máximo um. O limite de cada inserção reutiliza os
  suportes inalterados e avalia os termos novos com intervalos arredondados
  para fora, usando os polígonos originais. Uma aritmética não suportada ou
  uma norma não comprovada dispensa essa tentativa. O cache local usa o serial
  imutável do nó, no máximo 4096 entradas e 2 MiB de capacidade dos vetores;
  metadados da tabela ficam fora desse orçamento. Limpar o cache só perde uma
  oportunidade de poda. Nenhum vetor adicional é armazenado no próprio nó.
  Esta opção não extrai o testemunho ótimo do certificado KKT de discos/cones;
  seu dual pode ser mais fraco que o limite retornado pelo oráculo. Os
  contadores `path_dual_screen_children` e `path_dual_screen_prunes` registram
  avaliações e podas adicionais no corte corrente; não demonstram ganho de
  tempo, que exige medir o encerramento com o mesmo gap.
- `--path-strong-branching` / `path_strong_branching` compara os limites de
  todas as inserções dos três polígonos ausentes mais distantes e escolhe o
  candidato com maior mínimo desses limites. Isso só escolhe o ramo completo
  a expandir; não elimina regiões ou posições sem o teste de bound existente.
  A seleção pode melhorar ou piorar a trajetória e acrescenta trabalho por nó.

Geometria por referência e cache por segmento devem preservar caminhos,
limites, contagens e trace sob orçamento de chamadas igual, sem interferência
do limite de tempo. As demais opções podem mudar a busca: valide cobertura,
preservação dos limites e o esforço para fechar o mesmo gap. Tempo até um
teto de chamadas é custo de um trecho de busca, não tempo de solução.

`prepared_visit_queries` (padrão true) prepara uma vez caixas e arestas dos
polígonos originais, e prepara os segmentos de cada caminho consultado. A
sobrecarga preparada e a consulta sem preparação compartilham o mesmo
algoritmo em `unordered_geometry.cpp`, incluindo pertencimento, projeções,
distâncias, posição de primeira visita e critérios de desempate.
Além disso, a busca retém os contatos calculados para o último caminho,
conferindo todos os bits das coordenadas antes de reutilizá-los. Isso evita
repetir consultas entre a verificação de um incumbente e a escolha do ramo.
Polígonos e tolerância permanecem constantes durante essa retenção.
Cada busca/worker do portfólio tem sua própria preparação; ela não é guardada
nos nós. A memória adicional é linear nos vértices, tamanho do caminho e
número de polígonos. `--no-prepared-visits` desativa ambos os reaproveitamentos.
`visit_query_evaluations` e `visit_query_cache_hits` contam consultas executadas
e reaproveitadas nas fases de cobertura, ramificação e finalização; consultas
específicas da raiz e decomposição não fazem parte desses contadores.

### Limites superiores de visita

`visit_upper_bounds` (padrão true; `--no-visit-upper-bounds` para ablação)
evita contatos exatos de regiões que não podem mudar a ramificação. Cada região
guarda uma âncora: o ponto da região mais próximo do caminho no seu último
contato exato positivo (inicialmente o primeiro vértice). Como a âncora
pertence à região, a distância do caminho atual até ela limita superiormente a
distância do caminho à região, com custo linear no número de segmentos. Na
escolha do polígono mais distante, as regiões são percorridas por limite
superior decrescente e só recebem contato exato quando esse limite, com folga
relativa de `1e-9` para arredondamento, ainda alcança o máximo corrente. Com o
lookahead, o limiar é o K-ésimo maior contato exato dos candidatos ausentes.
O desempate pelo menor índice é reproduzido, então polígono escolhido, ordem
dos candidatos, caminhos, limites e contagens são idênticos aos da varredura
completa; o teste `same_search` compara as duas. A checagem de cobertura testa
primeiro a última região encontrada descoberta, o que não muda seu resultado.
`visit_bound_skips` conta os contatos evitados. A raiz, o branching aprendido
e o strong branching usam a varredura completa. Sem lookahead, só se ordenam
(desde 2026-10-12) as regiões cujo limite alcança o contato exato da região
de maior limite, que é a primeira da ordem e só faz o máximo crescer: as demais
seriam puladas de qualquer forma, então visitas, ordem e contagens são as
mesmas. Antes, as 100 regiões de uma instância eram ordenadas em cada nó
(~7% do tempo).

### Opções experimentais de 2026-10-05

Desativadas por padrão; resultados e decisão em
[`unordered-tpp-experiments.md`](unordered-tpp-experiments.md).

- `--window-lns` / `window_lns`: LNS exata por janelas. Uma janela é uma
  sequência de contatos consecutivos do incumbente entre dois pontos fixos `a`
  e `b`; as regiões não visitadas pelo restante fixo do caminho formam um TPP
  de extremos fixos resolvido por esta mesma busca, partindo da janela atual
  como incumbente. Uma janela estritamente menor é emendada e o caminho inteiro
  é revalidado por `improve`, portanto só o limite superior pode mudar. A
  largura começa em `window_lns_size` e cresce 50% a cada varredura sem melhora,
  até `window_lns_max_size`. O tempo total respeita
  `window_lns_time_fraction` do tempo decorrido (mínimo 0,5 s), em rajadas,
  com recuo exponencial após vizinhanças esgotadas. As chamadas do oráculo da
  LNS entram em `calls` e em `window_lns_calls`.
- `--insertion-lookahead K`: avalia os limites duais de inserção dos K
  polígonos ausentes mais distantes. Se algum não tem posição admissível, o nó
  inteiro é podado, com o maior mínimo desses candidatos como limite
  liquidado; a ramificação continua no mais distante. Para candidatos que não
  são o escolhido, a posição do segmento mais próximo é testada primeiro e a
  avaliação para na primeira posição admissível.
- `--parallel-nodes` (com `--threads N`): cada rodada expande até N nós da
  busca de melhor limite, cada um seguindo seu próprio mergulho, e avalia os
  oráculos de todos os filhos juntos. Nenhum nó fica em voo entre rodadas,
  portanto o limite da fronteira continua sendo um certificado. Com uma thread
  a busca é idêntica à serial.

### Busca local iterada inicial (2026-10-07)

`--primal-ils F` / `primal_ils_fraction` (desligada, `F = 0`): antes do B&B,
gasta a fração `F` do tempo restante numa busca local iterada (ILS) sobre o
melhor caminho inicial, com um contato por região. Só o limite superior muda:
todo tour melhor passa por `covered` e `improve`, e o LB e o certificado do B&B
continuam valendo. Vale para caminho e ciclo com `n >= 4`; a semente é fixa
(depende só de `n`). Componentes e padrões (escolhidos nas instâncias da Paula,
ver abaixo):

- **Busca local**, repetida até não melhorar: varredura de contatos
  (`best_contact` de cada região entre os vizinhos, o mesmo subproblema do BCD
  da Paula), 2-opt com contatos fixos e Or-opt com blocos de 1 a
  `primal_ils_block = 3` regiões; os contatos das pontas do bloco são
  reotimizados no novo intervalo. Listas de candidatos
  (`primal_ils_candidates = 10`): o Or-opt só tenta intervalos vizinhos de uma
  das 10 regiões mais próximas (distância entre fronteiras) de uma ponta do
  bloco, ~5× mais iterações por segundo em 100 regiões.
- **Perturbação**: `primal_ils_kicks = 1` *double bridge* aleatório.
- **Aceitação** (`primal_ils_reheat`, ligada): a da Paula, com limiar η
  relativo ao melhor tour, η₀ = 0,01, η ← 0,95 η a cada 10 iterações sem novo
  melhor e reaquecimento (η = η₀, tour corrente = melhor) abaixo de 1e-4.
  `--primal-ils-record` volta à folga *record-to-record* de 2% que cai com o
  tempo.
- **Reotimização exata por janelas** (`primal_ils_reorder = 8`): todo tour a
  até `primal_ils_polish = 1%` do melhor tem janelas de 8 posições
  consecutivas, a meia janela uma da outra, resolvidas por este mesmo B&B de
  ordem livre entre os contatos fixos vizinhos (gap 1e-9, até 20 mil chamadas
  e 0,5 s por janela), com a janela atual como caminho inicial. Com polígonos
  sobrepostos o caminho da janela pode visitar várias regiões num só contato
  ou ao longo de um segmento; cada região recebe então o primeiro toque ao
  longo do caminho, na ordem desses toques, o que preserva o comprimento.
  É isto que a descida por coordenadas (e o BCD da Paula) não consegue: ela
  estaciona quando contatos consecutivos coincidem. Sem `reorder`,
  `primal_ils_window` faz só o polimento de contatos com o oráculo convexo
  exato de ordem fixa (o tour inteiro de 100 regiões passa de 10 min por
  chamada; janelas de 8 custam milissegundos).
- **Parada**: a fração do tempo, ou `primal_ils_stagnation` iterações sem novo
  melhor (necessária sem limite de tempo).

Opções testadas e deixadas desligadas: swap de duas regiões (pior),
5 *double bridges* por perturbação (neutro), Or-opt com inversão (não
testado isoladamente) e polimento só de contatos (pior que o reordenamento).
Telemetria: `primal_ils_iterations`, `primal_ils_improvements`,
`primal_ils_seconds`, `primal_ils_polish_*`, `primal_ils_reorder_*` e
`incumbent_history` (tempo e comprimento normalizado de cada incumbente).
Avaliação:
[`tspn-paula-cycle-2026-10-06`](../../benchmarks/results-saved/README.md#tspn-paula-cycle-2026-10-06).

### Limite de inserções múltiplas (2026-10-07)

`--multi-insertion-bound` / `multi_insertion_bound` (desligado): ao expandir
um nó, eleva seu limite com os ganhos de inserção de **todas** as regiões
ausentes, não só da escolhida. Vale para caminho e ciclo e é herdado pelos
filhos, pois vale para toda a subárvore. Se alcança o corte, o nó é podado sem
chamar o oráculo.

Seja `S` a sequência parcial do nó, com os contatos `q_i` do caminho relaxado,
e `u_i` as direções unitárias dos elos (um elo de comprimento zero recebe a
direção vizinha, como em `path_insertion_dual`). Pela dualidade fraca, cada
elo cumpre `ℓ ≥ u·(b - a)`, e somando obtém-se
`D(u) = Σ_i min_{v∈C_i} (u_{i-1} - u_i)·v` (com os termos fixos dos extremos
no caminho). Toda completação do nó mantém `S` nessa ordem e põe cada região
ausente `r` em alguma lacuna `j`. Atalhar o trecho da lacuna até uma única
região `r` não aumenta o comprimento (desigualdade triangular), e nesse trecho
`|x_r - q_j| + |q_{j+1} - x_r| ≥ a·(x_r - q_j) + b·(q_{j+1} - x_r)` para as
direções `a`, `b` de `q_j` e `q_{j+1}` até o contato heurístico
`best_contact`. Trocar `u_j` por `(a, b)` muda só três termos: o de `r` e os
das duas regiões vizinhas. O ganho `g_{rj} ≥ 0` é essa diferença; ele é
truncado em zero porque manter `u_j` é sempre permitido.

- **Soma.** Lacunas não adjacentes mudam termos disjuntos, então seus ganhos
  se somam. Quando duas lacunas adjacentes mudam, o termo da região `R`
  compartilhada vira `suporte(R, X + Y - Z)`, com `Z` a normal do pai. Isso é
  pelo menos `suporte(X) + suporte(Y) - max_R Z·v`, ou seja, perde no máximo
  a largura `c` de `R` ao longo de `Z` (zero para um ponto). Para qualquer
  conjunto aleatório `I` de lacunas com marginais `π_j`, o valor dual é pelo
  menos `D + Σ_j π_j w_j - Σ P(j, j+1 ∈ I) c`, onde `w_j` é o maior ganho entre
  as regiões postas na lacuna `j`.
- **Cobertura.** O adversário escolhe a lacuna de cada região ausente. Preços
  `p_r ≥ 0` com `Σ_{r: g_{rj} ≤ t} p_r ≤ π_j t` para toda lacuna `j` e todo
  limiar `t` dão `π_j w_j ≥ Σ_{r em j} p_r`, logo `Σ_j π_j w_j ≥ Σ_r p_r` para
  qualquer completação. Os preços são gulosos: as regiões em ordem crescente
  do menor ganho ponderado recebem a maior folga restante. Árvores de segmento
  por lacuna mantêm `π_j g_j(s) - prefixo_j(s)` com soma em intervalo e mínimo,
  em `O(m·k·log m)` por estratégia.
- **Estratégias.** O limite é `D` mais o maior entre: o maior ganho mínimo de
  uma única região; todas as lacunas (`π = 1`, toda adjacência paga `c`); a
  alternância pura (`π = 1/2`, sem pares; num ciclo ímpar um par coincide
  metade das vezes, no `c` mínimo); e "cortes" nas regiões com `c > τ`, para
  `τ = 0` e para a mediana. As lacunas vizinhas de um corte alternam dentro da
  sua sequência (`π = 1/2`), e uma região mantida paga `c`, `c/2` ou 0 conforme
  quantas das suas lacunas alternam.
- **Aritmética (provada desde 2026-10-09).** `D` vem cercado do dual
  provado do nó (ver *Prova em binary64*). Cada ganho é o extremo inferior do
  cerco de `tpp_convex_binary_insertion_gain`, e cada largura, um limite
  superior. Um elo novo de comprimento zero pode ficar nulo ou receber `u_j`;
  vale o que dá o ganho maior, e ambos são factíveis. Os preços gulosos são só
  propostas e são encolhidos `(4m+16)·2^-53` em termos relativos. Cada vetor
  de preços é conferido contra todas as restrições `Σ_{r: g_{rj} ≤ t} p_r ≤ π_j t`,
  com somas de prefixo arredondadas para cima. Se alguma falha, os preços são
  reescalados pelo maior fator que as cumpre e conferidos de novo, ou
  descartados. A soma é arredondada para baixo, e as larguras pagas, para
  cima. Antes, o limite subtraía uma margem fixa de `1e-12·escala·(k+2)·(m+2)`.
  Em 4.000 nós aleatórios (caminho e ciclo, com pontos, segmentos e polígonos
  e elos zero), o limite novo coincide com o antigo até 1e-9 relativo. Com
  limite de chamadas, as buscas da Paula ficam praticamente iguais, a ~15% a
  mais de tempo por chamada da opção.
- **Custo.** `O(m·k)` contatos `best_contact` e suportes por nó expandido, mais
  três precificações. Com mergulhos, isso é ~5% do tempo no ciclo de 100
  polígonos e ~1–2% no caminho com pontos. Com `lazy`, que faz uma chamada do
  oráculo por nó, sobe para ~20% e ~12% (`sample`: `best_contact` e as árvores
  de segmento).
- **Telemetria:** `multi_insertion_calls`, `_improvements`, `_prunes`,
  `_seconds` e `_gain` (soma das elevações).

Testes: `tpp-tspn-tests` compara o limite com o ótimo exaustivo de todas as
completações de 60 sequências parciais aleatórias (pontos, segmentos e
caixas; caminho e ciclo; contatos arbitrários e coincidentes; 360
verificações, 87 delas a menos de 20% do ótimo) e acrescenta dois modos às
comparações exaustivas da busca (sozinho, e com `lazy` sem mergulhos). Em
`tpp-unordered-tests`, dois modos novos fazem o mesmo para o caminho. Os
testes passam também sob ASan/UBSan. Avaliação:
[`tspn-paula-lower-bound-2026-10-07`](../../benchmarks/results-saved/README.md#tspn-paula-lower-bound-2026-10-07).

## Certificado convexo e interseções

A API `tpp_convex_solve_certified` delega ao oráculo híbrido seguro descrito em
[`certified-convex-oracle.md`](certified-convex-oracle.md). O `workspace` reutiliza
polígonos já normalizados em aritmética racional entre chamadas da mesma busca;
as entradas do cache são identificadas e conferidas pelas coordenadas binárias
completas e seu tamanho é limitado. O oráculo tenta o solver geométrico
em `double`, reconstrói os contatos e verifica sua proveniência e otimalidade com
predicados racionais. Se não conseguir certificá-los, resolve a sequência pelo
fallback racional: recorrência para polígonos disjuntos e mapas direcionais para
polígonos com interseção. Um limite dual racional suficiente também pode encerrar
a chamada quando existe um corte finito. A proteção vale para essa API; as APIs
antigas de ordem fixa não foram redirecionadas.

O despacho entre disjuntos/intersectantes conserva em cache a classificação
racional de pares já preparados, com as condições e limites de retenção
descritos no contrato do oráculo. `--no-oracle-dispatch-cache` repete esse
despacho para comparar runtime no mesmo binário. Isso não modifica a agenda,
os contatos ou os limites da busca. `oracle_dispatch_pair_queries`,
`oracle_dispatch_pair_cache_hits` e `oracle_dispatch_pair_exact_checks` ajudam
a separar reaproveitamento da geometria de mudanças na árvore; o `profile`
também exporta `convex_dispatch_seconds` e `convex_bound_evaluation_seconds`.
`--no-oracle-interval-geometry-cache` isola o reaproveitamento dos vértices
binários normalizados usados na proposta intervalar. Sua preparação aparece
em `convex_proposal_preparation_seconds`; ambos os caches mantêm o mesmo
replay, pertencimento e certificado do oráculo seguro.

`--interpolated-zero-dual` ativa uma proposta dual intervalar adicional para
elos curtos/coincidentes, documentada no contrato do oráculo. Essa opção
experimental não assume que contatos próximos são iguais, não perturba os
polígonos e não altera os gaps solicitados. Permanece desativada por padrão.

Para regiões convexas $C_1,\ldots,C_m$ e vetores $u_0,\ldots,u_m$ com norma no máximo 1,
um limite inferior é

$$
D(u) = (t-s)\cdot u_m + \sum_{i=1}^{m}\min_{v\in C_i}(v-s)\cdot(u_{i-1}-u_i).
$$

Basta minimizar o produto escalar sobre os vértices de cada região. A desigualdade
$u\cdot d\leq\|d\|$ e o cancelamento dos termos intermediários provam a validade.
Assim, o comprimento de um caminho retornado pelo solver não é usado automaticamente
como limite inferior. Atribuições diferentes de direções em segmentos de comprimento
zero também são testadas, sempre dentro da bola unitária.

**Prova em binary64 (2026-10-09).** Os limites de inserção do caminho
(`path_insertion_dual`/`path_insertion_bound_at`, a triagem padrão) e os de
inserções múltiplas não subtraem mais uma margem fixa. Eles usam
`tpp_convex_binary_path_dual`, `tpp_convex_binary_cycle_dual` e
`tpp_convex_binary_insertion_gain`, de `tpp/convex/dual.h`:

- **Direções.** Cada `u_i` é o vetor binary64 do elo, encurtado por `2^-49`.
  No modelo padrão (erro relativo de cada operação até `u = 2^-53`, mais
  `2^-1075` absoluto num produto com underflow), um quadrado da norma
  calculado até `1 - 2^-50` prova que a norma exata é no máximo 1. Se o teste
  falha, a prova vem dos quadrados intervalares de `binary_dual_feasible`. Um
  vetor não provado vira zero, que é sempre factível.
- **Suportes.** Para cada vértice, `t = dx·nx + dy·ny` (`dx = v.x - o.x`,
  `nx = a.x - b.x`) é calculado em binary64 e fica a no máximo
  `4,0000001·u·(|dx||nx| + |dy||ny|) + 2^-1074` do valor exato. Um FMA não
  piora isso. O mínimo calculado, alargado por
  `E = 2^-50·(mx·|nx| + my·|ny|) + 2^-1070`, onde `mx` e `my` são as maiores
  diferenças calculadas, cerca o suporte exato. Uma normal exatamente nula dá
  suporte e largura exatamente zero, e um ponto tem largura zero.
- **Somas.** As somas são arredondadas para fora, um valor representável por
  operação. O piso `|t - s|` vem de uma raiz intervalar.
- **Ambiente.** Fora do ambiente intervalar (arredondamento não ao mais
  próximo, flush-to-zero, fast-math), o dual é inválido e cada limite se reduz
  ao piso, o que é válido e fraco.

O limite de erro *a priori* substitui os intervalos dirigidos só porque é
cerca de 4× mais barato nos suportes. A mesma aritmética prova a triagem de
inserção do ciclo (`tpp_convex_binary_cycle_insertion_bounds`; ver
[`tspn.md`](tspn.md#cyclic-insertion-bounds)). Nos 40 casos do corpus de caminhos
(`--stride 14`, gap 1e-3), as buscas ficam idênticas às da versão com margem
(mesmas chamadas e nós) e o tempo total sobe 1,5%.

O caminho de pontos interiores em `certified_refinement.cpp` permanece no código,
mas não é chamado por essa API. O fallback ativo usa `boost::multiprecision::cpp_rational`.
O resultado global ainda emprega tolerâncias de visita e de gap; `exact` significa que

```
upper_bound - lower_bound <= absolute_gap + relative_gap * abs(upper_bound)
```

Os padrões são `absolute_gap = 1e-7`, `relative_gap = 1e-9` e tolerância de visita
`1e-8`, nas unidades das coordenadas. O dual não usa margem de arredondamento
(ver acima).
Vértices consecutivos separados por até `1e-4` da tolerância de visita são unidos;
o limite inferior final desconta duas vezes a soma dos deslocamentos removidos.
Isso evita peças espúrias quase degeneradas, como as produzidas por dois vértices
que diferem por aproximadamente `3e-15` na instância 57 da suíte de desenvolvimento.
Após a normalização afim, os extremos exportados são restaurados aos valores de
entrada. Se a conversão de volta deslocou um extremo, os limites são alargados
pela soma desses deslocamentos e o status de gap é recalculado.

Uma falha em fechar o certificado numérico não autoriza declarar otimalidade.
O resultado recebe `numerical_limit`, preservando caminho e limites. Nos limites
de tempo/chamadas, filhos ainda não avaliados conservam o limite do pai. A fronteira,
o nó da descida e as regiões já podadas participam do certificado global.
Isso descreve o gap não fechado de um resultado utilizável. Falhas geométricas
irrecuperáveis, como caminho não finito, peça atribuída não visitada ou falha do
ponto interior, podem lançar exceção sem devolver caminho e limites.

## Compilação e uso

Na raiz do projeto:

```bash
python3 benchmarks/tpp.py build tpp-unordered tpp-unordered-tests
.build/tools/bin/tpp-unordered < packages/nonconvex-tpp/cpp/tests/unordered-example.txt
```

São mantidos os requisitos de compilador e OpenMP do projeto. Eigen e Boost são
dependências de headers do certificado (`build --fetch-deps` as obtém sem root).
O modo antigo `-DTARGET=main-unordered`, que gera o executável `tpp`, continua
disponível.

Formato de entrada por espaços/brancos:

```
sx sy tx ty polygon_count max_calls max_seconds
vertex_count x0 y0 x1 y1 ...
... uma linha por polígono ...
```

A saída JSON inclui `path`, `order` (índices a partir de zero, pela primeira visita),
`lower_bound`, `upper_bound`, `exact`, `termination`, `calls`, `fallback_calls`,
motivos de fallback e contadores de diagnóstico,
`nodes`, `sibling_bound_prunes`, `oracle_dual_cutoff_prunes`, os dois contadores de
ramificação, `peak_queue`, `seconds` e `profile`.
A API C++ não tem limite de busca por padrão. A CLI exige limites explícitos.
Com `--initial-path`, a CLI lê após os polígonos a contagem de pontos do caminho
e seus pares `x y`, incluindo os extremos. Sem essa opção, a entrada antiga e a
heurística padrão permanecem iguais.
O limite de tempo é cooperativo: uma chamada geométrica/decomposição já iniciada
pode excedê-lo; o pré-processamento e partes da heurística inicial também não
consultam o limite a cada operação. `calls` conta invocações do oráculo convexo certificado,
incluindo o refinamento inicial opcional; `initial_convex_refinement_calls` separa essa
chamada das chamadas da busca.
Com gap positivo ou cutoff finito, uma chamada cuja prova intervalar falha usa o
polimento em ponto flutuante de `tpp_convex_solve_float_certified` no lugar do
replay exato e das recuperações racionais
([contrato](certified-convex-oracle.md#oráculo-em-ponto-flutuante-experimental-2026-10-08)).
`oracle_float_calls` conta as chamadas fechadas por ele e
`oracle_float_fallbacks`, as que ficaram abertas e terminaram no oráculo
híbrido. `--no-float-recovery` restaura o fluxo anterior para ablações.
No modo caminho, cada chamada fecha de exatamente um jeito:
`calls = oracle_interval_bound_calls + oracle_float_calls + oracle_rational_calls`.
As racionais se dividem em `oracle_exact_replay_calls` (replay exato e KKT),
`oracle_filtered_calls`, `oracle_touching_calls` e `fallback_calls` (solver
racional completo). `oracle_unverified_fallbacks` conta as chamadas do solver
racional completo cujo caminho não passou no certificado KKT exato: elas
devolvem só limites certificados, possivelmente com gap aberto. Como o teste
KKT é necessário e suficiente, um valor diferente de zero indica um caminho não
ótimo da construção (ou um erro do verificador), a investigar. Fora delas, `rational_membership_predicates` conta os sinais
de pertencimento que nem intervalos nem o determinante inteiro decidiram, e
`exact_polygon_preparations` conta os polígonos convertidos para racional no
cache do workspace (uma vez por polígono e por worker). No ciclo vale a mesma
partição: prova intervalar de um candidato da construção, polimento ou fluxo
exato ([estágio binary64 do ciclo](convex-cycle.md#binary64-stage-with-a-requested-gap-2026-10-08));
`fallback_calls` conta as chamadas com recuperação racional. Chamadas com pontos
ou segmentos no modo caminho também tentam o oráculo em ponto flutuante antes do
fluxo exato (`--no-float-degenerate` desliga).
Exemplo (caso 156): padrão com 0 chamadas racionais, 4 sinais racionais e 70
preparações; `--no-float-recovery` com 3.318 chamadas racionais (1.677 replay,
1.641 filtradas).
`--oracle-capture FILE` grava as chamadas do oráculo em JSONL;
`--oracle-capture-every K` e `--oracle-capture-min-seconds S` amostram
execuções longas, e `tpp-convex-path-oracle-replay` reexecuta as chamadas
capturadas nos dois oráculos.
`termination` distingue `optimal`, `call_limit`, `time_limit`,
`numerical_limit` e `interrupted`. `Ctrl+C` no executável nativo solicita uma
parada cooperativa: a chamada convexa/decomposição em andamento termina, a
fronteira restante mantém seu limite inferior e o resultado inclui o incumbente
viável atual e sua trajetória.

### Organização da implementação

- `certified.cpp` adapta o resultado do oráculo híbrido para a API usada pela busca.
- `hybrid.cpp` orquestra o solver geométrico, a certificação e o fallback ativo.
- `certified_refinement.cpp` contém um método de pontos interiores que não é usado nessa API.
- `unordered.cpp` contém heurística, branch-and-bound, bounds e instrumentação.
- `unordered_geometry.cpp` contém operações puras de fecho convexo e contato.
- `unordered_runner.py` centraliza o protocolo de processo usado pelos benchmarks e
  campanhas Python.

Os headers `certified_internal.h` e `unordered_geometry.h` são internos aos seus
respectivos módulos e não ampliam a API pública.

Em `profile`, pré-processamento, heurística inicial, busca e finalização são fases
superiores disjuntas. O tempo da busca contém oráculo convexo, decomposição,
verificação de visitas e manutenção exclusiva da busca. O tempo do oráculo é
inclusivo e contém solver geométrico, verificação inicial do certificado e fallback;
o fallback ativo usa aritmética racional. O total de
verificação de visitas soma medições nas fases superiores e se sobrepõe a elas,
portanto não deve ser somado novamente. A semântica também acompanha cada resultado
em `profile.timing_semantics`.
Com múltiplas threads, `convex_oracle_seconds` soma a duração individual das
chamadas e pode exceder o tempo de parede. `convex_oracle_wall_seconds` conta o
tempo de parede de cada lote uma vez; `search_maintenance_seconds` usa essa medida.

```cpp
#include "tpp/nonconvex/unordered.h"

tpp::UnorderedTppSolveOptions options;
options.max_seconds = 30;
options.threads = 8; // Até oito filhos do mesmo nó, na mesma instância.
// Opcional: options.initial_path = caminho_factivel;
auto result = tpp::tpp_nonconvex_unordered_solve(start, target, polygons, options);
```

## Validação reproduzível

```bash
scripts/verify_unordered.sh
python3 benchmarks/tpp.py free-order-run \
  --seconds 2 --output benchmarks/workspace/runs/unordered/dev.jsonl
```

O teste C++ enumera todas as ordens e todas as combinações de peças de 86 instâncias,
comparando o melhor objetivo obtido com o resultado do B&B. Essa enumeração
reutiliza o mesmo oráculo convexo e a mesma decomposição, portanto não é uma
verificação independente desses componentes. Executa ainda 344 buscas
interrompidas com limites de chamadas 0, 1, 3 e 10, verificando a preservação dos limites.
Inclui caminhos fechados, regiões sobrepostas, regiões em L e U e orientações invertidas.

A validação independente abaixo usa SOCP/Gurobi por enumeração de ordens e de duas
regiões retangulares cuja união é um L. Não usa nossa decomposição nem nosso oráculo:

```bash
python3 packages/nonconvex-tpp/cpp/tests/validate_unordered_gurobi.py
```

Requer `gurobipy`, licença e Shapely somente para validação. São 24 instâncias, incluindo
8 que forçam a ramificação não convexa. O benchmark pode usar Shapely para verificar
independentemente a distância do caminho a cada polígono e a igualdade dos extremos;
sem Shapely, registra `valid: null`, não uma validação fictícia.

Para comparar com o checkout privado instalado, em modo caminho e uma thread:

```bash
third_party/tspn-socg/.venv/bin/python \
  benchmarks/tpp.py compare-external \
  --mode path --threads 1 --time-limit 2 --eps 0.000001
python3 benchmarks/tpp.py summarize-external \
  benchmarks/workspace/runs/unordered/dev.jsonl EXTERNAL_RESULTS.csv \
  --output benchmarks/workspace/runs/unordered/comparison
```

O adaptador externo exporta a trajetória bruta e uma candidata diagnóstica com
extremos encaixados, além de aplicar `benchmarks/_internal/unordered_validation.py`,
o mesmo validador independente usado nos caminhos próprios. Otimalidade declarada,
viabilidade bruta e viabilidade após encaixe são campos separados. O resumo exige
hashes iguais e modo `path`. A dificuldade original da suíte se refere
a ordem fixa, não necessariamente à dificuldade com ordem livre. Não se deve comparar
o antigo benchmark de ordem fixa com o externo de ordem livre como se fossem o mesmo
problema. Os resultados gerados ficam em `benchmarks/workspace/` e não entram no Git.

## Benchmark preservado

A comparação canônica atual com o solver de Fekete et al. mantém corpus, saídas,
análise e instruções em
[`benchmarks/results-saved/fekete-comparison`](../../benchmarks/results-saved/fekete-comparison/README.md).
Resultados temporais anteriores não fazem parte deste contrato de algoritmo.
