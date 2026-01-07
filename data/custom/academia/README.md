# Base de Dados – Academia (Custom)

## 1. Descrição Geral

Esta base de dados representa um **cenário simplificado de uma academia**, criada especificamente para **testes controlados** dentro do projeto.  
Ela complementa o uso de bases públicas complexas (como o Spider), permitindo validação previsível de consultas SQL, joins e relacionamentos.

A base foi projetada para ser:
- Pequena
- Totalmente compreensível
- Fácil de depurar
- Compatível com diferentes SGBDs

O banco utilizado é **SQLite**, por sua simplicidade e portabilidade.

---

## 2. Objetivo da Base

- Servir como **base customizada de testes**
- Permitir validação de resultados esperados
- Facilitar testes unitários e experimentos controlados
- Comparar comportamento com bases públicas maiores

---

## 3. Tecnologia Utilizada

- **SGBD:** SQLite
- **Formato:** Arquivo único (`.db`)
- **Compatibilidade:** SQLite / PostgreSQL / MySQL (com pequenas adaptações)

---

## 4. Estrutura de Arquivos

    academia/
    ├── academia.db # Banco SQLite
    ├── schema.sql # Definição do esquema relacional
    ├── data.sql # Inserção de dados de teste (opcional)
    └── README.md # Documentação da base

---

## 5. Esquema Relacional

### Tabela: ALUNO
| Atributo | Tipo | Descrição |
|--------|------|-----------|
| id | INTEGER | Identificador único do aluno (PK) |
| nome | TEXT | Nome do aluno |
| email | TEXT | Email do aluno |
| data_nascimento | DATE | Data de nascimento |

---

### Tabela: PLANO
| Atributo | Tipo | Descrição |
|--------|------|-----------|
| id | INTEGER | Identificador do plano (PK) |
| nome | TEXT | Nome do plano |
| valor_mensal | REAL | Valor mensal |

---

### Tabela: TREINADOR
| Atributo | Tipo | Descrição |
|--------|------|-----------|
| id | INTEGER | Identificador do treinador (PK) |
| nome | TEXT | Nome do treinador |
| especialidade | TEXT | Área de especialização |

---

### Tabela: MATRICULA
| Atributo | Tipo | Descrição |
|--------|------|-----------|
| id | INTEGER | Identificador da matrícula (PK) |
| aluno_id | INTEGER | Referência ao aluno (FK → ALUNO.id) |
| plano_id | INTEGER | Referência ao plano (FK → PLANO.id) |
| data_inicio | DATE | Data de início da matrícula |

---

### Tabela: TREINO
| Atributo | Tipo | Descrição |
|--------|------|-----------|
| id | INTEGER | Identificador do treino (PK) |
| aluno_id | INTEGER | Referência ao aluno (FK → ALUNO.id) |
| treinador_id | INTEGER | Referência ao treinador (FK → TREINADOR.id) |
| tipo | TEXT | Tipo de treino |

---

## 6. Relacionamentos

- ALUNO 1:N MATRICULA
- PLANO 1:N MATRICULA
- ALUNO 1:N TREINO
- TREINADOR 1:N TREINO

---

## 7. Criação do Banco

Para criar o banco localmente:

```bash
sqlite3 academia.db < schema.sql

