-- MySQL 初始化脚本
-- 创建必要的表结构

CREATE DATABASE IF NOT EXISTS standard_rag CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;

USE standard_rag;

-- 文档表
CREATE TABLE IF NOT EXISTS docs (
    doc_id VARCHAR(128) PRIMARY KEY,
    tenant_id VARCHAR(64) DEFAULT 'default',
    doc_name VARCHAR(256),
    source VARCHAR(512),
    mime VARCHAR(64),
    hash VARCHAR(64),
    version INT DEFAULT 1,
    access_groups JSON,
    meta JSON,
    chunking_strategy VARCHAR(128),
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_tenant (tenant_id),
    INDEX idx_source (source)
);

-- 分块表
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id VARCHAR(128) PRIMARY KEY,
    doc_id VARCHAR(128) NOT NULL,
    tenant_id VARCHAR(64) DEFAULT 'default',
    content TEXT,
    tokens INT DEFAULT 0,
    parent_chunk_id VARCHAR(128),
    section VARCHAR(256),
    access_groups JSON,
    meta JSON,
    is_table BOOLEAN DEFAULT FALSE,
    INDEX idx_doc (doc_id),
    INDEX idx_tenant (tenant_id),
    FOREIGN KEY (doc_id) REFERENCES docs(doc_id) ON DELETE CASCADE
);

-- 文件入库任务表
CREATE TABLE IF NOT EXISTS file_import_task (
    id INT AUTO_INCREMENT PRIMARY KEY,
    task_name VARCHAR(256),
    scan_path VARCHAR(512),
    collection_name VARCHAR(64),
    vector_dimension INT DEFAULT 512,
    chunk_size INT DEFAULT 800,
    chunk_overlap INT DEFAULT 100,
    index_type VARCHAR(32) DEFAULT 'IVF_FLAT',
    status VARCHAR(32) DEFAULT 'PENDING',
    total_files INT DEFAULT 0,
    processed_files INT DEFAULT 0,
    total_chunks INT DEFAULT 0,
    error_message TEXT,
    deleted INT DEFAULT 0,
    start_time DATETIME,
    end_time DATETIME,
    duration_ms BIGINT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP
);

-- 文件入库记录表
CREATE TABLE IF NOT EXISTS file_import_record (
    id INT AUTO_INCREMENT PRIMARY KEY,
    task_id INT NOT NULL,
    file_path VARCHAR(512),
    file_name VARCHAR(256),
    file_type VARCHAR(32),
    file_size BIGINT,
    file_hash VARCHAR(64),
    status VARCHAR(32) DEFAULT 'PENDING',
    chunk_count INT DEFAULT 0,
    error_message TEXT,
    deleted INT DEFAULT 0,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_task (task_id),
    INDEX idx_file_type (file_type),
    FOREIGN KEY (task_id) REFERENCES file_import_task(id) ON DELETE CASCADE
);

-- 评估结果表
CREATE TABLE IF NOT EXISTS eval_results (
    id INT AUTO_INCREMENT PRIMARY KEY,
    benchmark VARCHAR(64),
    num_samples INT,
    recall_at_5 FLOAT,
    recall_at_10 FLOAT,
    ndcg_at_10 FLOAT,
    mrr_at_10 FLOAT,
    latency_p50_ms FLOAT,
    latency_p95_ms FLOAT,
    per_sample JSON,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_benchmark (benchmark)
);
