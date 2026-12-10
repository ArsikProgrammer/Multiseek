-- Схема карты текста. PostgreSQL 16.
-- Одна строка map_page = страница одного содержимого на одном языке.
-- Блоки лежат в jsonb; координаты любого блока читаются по ключу
-- (content_hash, language, layer_kind, page_no), без чтения всей карты документа.

create table content (
    content_hash   char(64) primary key,
    size_bytes     bigint      not null,
    page_count     integer     not null,
    created_at     timestamptz not null default now()
);

-- Языковой слой содержимого. Язык может быть неизвестен на момент создания карты.
create table content_language (
    content_hash   char(64)    not null references content (content_hash) on delete cascade,
    language       varchar(8)  not null default 'und', -- ru, kk, en, und = не определён
    layer_kind     varchar(16) not null,               -- ORIGINAL, TRANSLATION
    source_hash    char(64),                           -- для перевода: хэш перевода платформы
    status         varchar(16) not null,               -- PENDING, READY, FAILED
    revision       bigint      not null default 1,
    updated_at     timestamptz not null default now(),
    primary key (content_hash, language, layer_kind)
);

-- Страница карты: блоки в порядке чтения.
-- Блок: {"block_id","order","text","bbox":{"x","y","w","h"},"table":{"row","col"},
--        "layer","confidence","exact"}
-- bbox = null означает: блок доступен для поиска, точных координат нет.
create table map_page (
    content_hash   char(64)    not null references content (content_hash) on delete cascade,
    language       varchar(8)  not null,
    layer_kind     varchar(16) not null,
    page_no        integer     not null check (page_no >= 1),
    page_width_pt  numeric(10, 2),
    page_height_pt numeric(10, 2),
    rotation       smallint    not null default 0,
    blocks         jsonb       not null,
    revision       bigint      not null default 1,
    primary key (content_hash, language, layer_kind, page_no)
);

-- Файл каталога. Атрибуты меняются часто и текст не трогают.
create table file (
    file_id        uuid        primary key,
    content_hash   char(64)    not null references content (content_hash),
    path           text        not null,
    title          text,
    author         text,
    doc_date       date,
    perm_mask      bigint      not null,          -- требуемые разрешения файла
    attributes     jsonb       not null default '{}'::jsonb,
    updated_at     timestamptz not null default now()
);

create index file_content on file (content_hash);
create index file_attributes on file using gin (attributes jsonb_path_ops);

-- Справочные значения для фильтра "значение из набора".
create table dictionary_value (
    dictionary     varchar(64) not null,
    value_id       varchar(64) not null,
    label          text        not null,
    primary key (dictionary, value_id)
);

-- Состояние обработки содержимого: возобновление OCR после сбоя,
-- защита от повторной обработки готовых страниц.
create table ingest_job (
    content_hash   char(64)    not null references content (content_hash) on delete cascade,
    stage          varchar(24) not null,          -- EXTRACT, OCR, MERGE, INDEX
    status         varchar(16) not null,          -- PENDING, RUNNING, DONE, FAILED
    attempts       integer     not null default 0,
    last_error     text,
    heartbeat_at   timestamptz,
    updated_at     timestamptz not null default now(),
    primary key (content_hash, stage)
);

create table ocr_page (
    content_hash   char(64)    not null references content (content_hash) on delete cascade,
    page_no        integer     not null,
    status         varchar(16) not null,          -- PENDING, DONE, FAILED
    payload        jsonb,                         -- блоки страницы от OCR
    engine         varchar(32),
    updated_at     timestamptz not null default now(),
    primary key (content_hash, page_no)
);

-- Журнал обработки событий: повторная доставка не создаёт дубликатов.
create table consumed_event (
    event_id       uuid        primary key,
    topic          varchar(64) not null,
    consumed_at    timestamptz not null default now()
);

-- Список документов с ошибками для мониторинга.
create view failed_document as
select j.content_hash,
       j.stage,
       j.attempts,
       j.last_error,
       j.updated_at
from ingest_job j
where j.status = 'FAILED';
