"""Format of each state championship. Read from the 2026 edition on Soccerway
(first-phase table and who met whom in the knockout); the states whose 2027
regulation changed were updated from the federations (December 2026)."""

S4 = [{"name": "semifinal", "legs": 2, "ties": [(1, 4), (2, 3)]}]
S4_1 = [{"name": "semifinal", "legs": 1, "ties": [(1, 4), (2, 3)]}]
Q8_1 = [{"name": "quarterfinal", "legs": 1, "ties": [(1, 8), (4, 5), (2, 7), (3, 6)]}]
Q8_2 = [{"name": "quarterfinal", "legs": 2, "ties": [(1, 8), (4, 5), (2, 7), (3, 6)]}]
SF_W2 = [{"name": "semifinal", "legs": 2, "ties": [("W0", "W1"), ("W2", "W3")]}]
SF_W1 = [{"name": "semifinal", "legs": 1, "ties": [("W0", "W1"), ("W2", "W3")]}]
Q6_1 = [{"name": "quarterfinal", "legs": 1, "ties": [(3, 6), (4, 5)]}]
Q6_2 = [{"name": "quarterfinal", "legs": 2, "ties": [(3, 6), (4, 5)]}]
SF_BYE2 = [{"name": "semifinal", "legs": 2, "ties": [(1, "W1"), (2, "W0")]}]
# Two groups ranked apart, order interleaved: 1=A1, 2=B1, 3=A2, 4=B2, ..., 7=A4, 8=B4
Q8_CROSS_2 = [{"name": "quarterfinal", "legs": 2, "ties": [(1, 8), (4, 5), (2, 7), (3, 6)]}]


def final(legs):
    return [{"name": "final", "legs": legs, "ties": [("W0", "W1")]}]


SPECS = {
    "acreano": dict(name="Campeonato Acreano", first=("single", None), ko=S4 + final(1),
                    text="8 clubes em turno único; semifinais em dois jogos (1º×4º, 2º×3º) e final em jogo único."),
    "alagoano": dict(name="Campeonato Alagoano", first=("single", None), ko=S4 + final(2),
                     text="8 clubes em turno único; semifinais e final em dois jogos."),
    "amapaense": dict(name="Campeonato Amapaense", first=("single", None), ko=S4 + final(1),
                      text="8 clubes em turno único; semifinais em dois jogos e final em jogo único."),
    "amazonense": dict(name="Campeonato Amazonense", first=("single", None), ko=S4_1 + final(1),
                       text="Aproximação: em 2026 foram dois turnos com mata-mata próprio e uma final entre os "
                            "campeões dos turnos. Aqui: turno único com 8 clubes, semifinais e final em jogo único."),
    "baiano": dict(name="Campeonato Baiano", first=("single", None), ko=S4_1 + final(1),
                   text="10 clubes em turno único; semifinais e final em jogo único."),
    "brasiliense": dict(name="Campeonato Brasiliense", first=("single", None), ko=S4 + final(1),
                        text="10 clubes em turno único; semifinais em dois jogos e final em jogo único."),
    "capixaba": dict(name="Campeonato Capixaba", first=("single", None), ko=Q8_2 + SF_W2 + final(2),
                     text="10 clubes em turno único; quartas (1º×8º, 4º×5º, 2º×7º, 3º×6º), semifinais e final "
                          "em dois jogos."),
    "carioca": dict(name="Campeonato Carioca", first=("partial", 6), ko=Q8_1 + SF_W2 + final(2), relegated=1,
                    text="12 clubes em dois grupos de 6, cada clube enfrenta os 6 do outro grupo (aqui: 6 "
                         "adversários sorteados), classificação geral; quartas em jogo único, semifinais e final "
                         "em dois jogos; o último cai."),
    "catarinense": dict(name="Campeonato Catarinense", first=("single", None), ko=Q8_2 + SF_W2 + final(2),
                        text="10 clubes em turno único (tabela de 2027). Mata-mata de 2027 não confirmado; aqui: "
                             "quartas (1º×8º, 4º×5º, 2º×7º, 3º×6º), semifinais e final em dois jogos."),
    "cearense": dict(name="Campeonato Cearense", first=("single", None), ko=S4 + final(2),
                     text="Novo em 2027: 10 clubes em turno único (9 rodadas); os 4 primeiros vão às semifinais "
                          "(1º×4º, 2º×3º), semifinais e final em dois jogos; os 2 últimos caem."),
    "gaucho": dict(name="Campeonato Gaúcho", first=("partial", 6), ko=Q8_1 + SF_W2 + final(2),
                   text="12 clubes, 6 jogos por clube na primeira fase (aqui: adversários sorteados); quartas em "
                        "jogo único, semifinais e final em dois jogos."),
    "goiano": dict(name="Campeonato Goiano", first=("partial", 8), ko=Q8_2 + SF_W2 + final(2),
                   text="12 clubes, 8 jogos por clube na primeira fase (aqui: adversários sorteados); quartas, "
                        "semifinais e final em dois jogos."),
    "maranhense": dict(name="Campeonato Maranhense", first=("single", None), ko=S4 + final(2),
                       text="8 clubes em turno único (28 jogos); semifinais e final em dois jogos; só o último cai."),
    "matogrossense": dict(name="Campeonato Mato-Grossense", first=("single", None), ko=Q6_1 + SF_BYE2 + final(2),
                          text="10 clubes em turno único; 1º e 2º vão direto à semifinal; quartas em jogo único "
                               "(3º×6º, 4º×5º); semifinais (1º × vencedor de 4º×5º, 2º × vencedor de 3º×6º) e "
                               "final em dois jogos."),
    "mineiro": dict(name="Campeonato Mineiro", first=("cross", None), ko=Q8_CROSS_2 + SF_W2 + final(2),
                    text="Novo em 2027: dois grupos de 6, cada clube enfrenta os 6 do outro grupo; os 4 primeiros "
                         "de cada grupo vão às quartas (A1×B4, B2×A3, B1×A4, A2×B3); mata-mata todo em dois jogos; "
                         "o último de cada grupo cai."),
    "paraense": dict(name="Campeonato Paraense", first=("partial", 6), ko=Q8_1 + SF_W1 + final(2),
                     text="12 clubes, 6 jogos por clube na primeira fase (aqui: adversários sorteados); quartas e "
                          "semifinais em jogo único, final em dois jogos."),
    "paraibano": dict(name="Campeonato Paraibano", first=("single", None), ko=S4 + final(1),
                      text="10 clubes em turno único (9 rodadas); semifinais em dois jogos (1º×4º, 2º×3º) e, "
                           "novidade de 2027, final em jogo único; os 2 últimos caem."),
    "paranaense": dict(name="Campeonato Paranaense", first=("partial", 6), ko=Q8_2 + SF_W2 + final(2),
                       text="12 clubes, 6 jogos por clube na primeira fase (aqui: adversários sorteados); quartas, "
                            "semifinais e final em dois jogos."),
    "pernambucano": dict(name="Campeonato Pernambucano", first=("single", None), ko=Q6_2 + SF_BYE2 + final(2),
                         text="Novo em 2027 (unificado): 10 clubes em turno único; 1º e 2º direto à semifinal; "
                              "quartas (3º×6º, 4º×5º), semifinais e final em dois jogos."),
    "piauiense": dict(name="Campeonato Piauiense", first=("single", None), ko=S4 + final(2),
                      text="8 clubes em turno único; semifinais e final em dois jogos."),
    "potiguar": dict(name="Campeonato Potiguar", first=("single", None), ko=Q6_2 + SF_BYE2 + final(2),
                     text="8 clubes em turno único; 1º e 2º direto à semifinal; quartas (3º×6º, 4º×5º), "
                          "semifinais e final em dois jogos."),
    "rondoniense": dict(name="Campeonato Rondoniense", first=("groups", None), ko=S4 + final(2),
                        text="8 clubes em dois grupos de 4, turno e returno dentro do grupo; os 2 primeiros de cada "
                             "grupo vão às semifinais (A1×B2, B1×A2); semifinais e final em dois jogos."),
    "roraimense": dict(name="Campeonato Roraimense", first=("single", None), ko=S4_1 + final(1),
                       text="7 clubes em turno único; semifinais e final em jogo único."),
    "sergipano": dict(name="Campeonato Sergipano", first=("single", None),
                      ko=[{"name": "quarterfinal", "legs": 1, "ties": [(2, 7), (3, 6), (4, 5)]},
                          {"name": "semifinal", "legs": 2, "ties": [(1, "W1"), ("W0", "W2")]}] + final(2),
                      text="10 clubes em dois grupos de 5, cada clube enfrenta os do outro grupo em ida e volta (tabela de 2027), classificação geral; o 1º vai direto à semifinal; quartas em jogo único (2º×7º, "
                           "3º×6º, 4º×5º); semifinais (1º × vencedor de 3º×6º; vencedores de 2º×7º e 4º×5º) e "
                           "final em dois jogos."),
    "sul-matogrossense": dict(name="Campeonato Sul-Mato-Grossense", first=("single", None),
                              ko=Q6_2 + SF_BYE2 + final(2),
                              text="10 clubes em turno único; 1º e 2º direto à semifinal; quartas (3º×6º, 4º×5º), "
                                   "semifinais e final em dois jogos."),
    "tocantinense": dict(name="Campeonato Tocantinense", first=("single", None), ko=S4 + final(2),
                         text="8 clubes em turno único; semifinais e final em dois jogos."),
}
