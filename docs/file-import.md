# 文件入库功能

## 一、功能概述

从指定目录批量扫描文件，自动解析、分块、向量化后存入 Milvus 向量库，支持：
- 可配置扫描路径、集合名称、向量维度、分块参数
- 任务暂停/继续
- 文件去重
- 进度实时显示
- 与文档管理页面统一展示

## 二、数据流

```
扫描目录 → 解析文件 → 文本分块 → 向量化 → 存储
    ↓          ↓          ↓         ↓        ↓
file_import_task  →  file_import_record  →  document_chunks
                                      ↓
                              Milvus (向量)
                                      ↓
                              documents (统一展示)
```

## 三、数据库表

### 3.1 file_import_task（入库任务）

```sql
CREATE TABLE file_import_task (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    task_name VARCHAR(255) NOT NULL COMMENT '任务名称',
    scan_path VARCHAR(500) NOT NULL COMMENT '扫描路径',
    collection_name VARCHAR(100) NOT NULL COMMENT 'Milvus集合名',
    vector_dimension INT DEFAULT 512 COMMENT '向量维度',
    chunk_size INT DEFAULT 800 COMMENT '分块大小',
    chunk_overlap INT DEFAULT 100 COMMENT '分块重叠',
    index_type VARCHAR(50) DEFAULT 'IVF_FLAT' COMMENT '索引类型',
    status VARCHAR(20) DEFAULT 'PENDING' COMMENT 'PENDING/RUNNING/PAUSED/COMPLETED/FAILED',
    total_files INT DEFAULT 0 COMMENT '总文件数',
    processed_files INT DEFAULT 0 COMMENT '已处理数',
    total_chunks INT DEFAULT 0 COMMENT '总分块数',
    error_message TEXT COMMENT '错误信息',
    deleted TINYINT DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_status (status)
) COMMENT '文件入库任务表';
```

### 3.2 file_import_record（入库记录）

```sql
CREATE TABLE file_import_record (
    id BIGINT AUTO_INCREMENT PRIMARY KEY,
    task_id BIGINT NOT NULL COMMENT '任务ID',
    file_path VARCHAR(500) NOT NULL COMMENT '文件完整路径',
    file_name VARCHAR(255) NOT NULL COMMENT '文件名',
    file_type VARCHAR(50) NOT NULL COMMENT '文件类型',
    file_size BIGINT NOT NULL COMMENT '文件大小(字节)',
    file_hash VARCHAR(64) COMMENT '文件MD5哈希',
    status VARCHAR(20) DEFAULT 'PENDING' COMMENT 'PENDING/PROCESSING/COMPLETED/FAILED/SKIPPED',
    chunk_count INT DEFAULT 0 COMMENT '分块数量',
    error_message TEXT COMMENT '错误信息',
    deleted TINYINT DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
    INDEX idx_task_id (task_id),
    INDEX idx_status (status),
    INDEX idx_file_type (file_type)
) COMMENT '文件入库记录表';
```

## 四、API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/file-import/task` | 创建任务 |
| POST | `/api/file-import/task/{id}/start` | 启动任务 |
| POST | `/api/file-import/task/{id}/pause` | 暂停任务 |
| POST | `/api/file-import/task/{id}/resume` | 继续任务 |
| GET | `/api/file-import/task/{id}/progress` | 获取进度 |
| GET | `/api/file-import/task/{id}/files` | 文件列表（分页） |
| GET | `/api/file-import/record/{id}/chunks` | 分块详情 |
| DELETE | `/api/file-import/task/{id}` | 删除任务 |
| GET | `/api/file-import/tasks` | 所有任务列表 |

### 4.1 创建任务

**请求：**
```json
POST /api/file-import/task
Content-Type: application/json

{
  "taskName": "RAG文档入库",
  "scanPath": "C:/Users/longlei/Desktop/files/RAG",
  "collectionName": "documents_bge",
  "vectorDimension": 512,
  "chunkSize": 800,
  "chunkOverlap": 100,
  "indexType": "IVF_FLAT"
}
```

**响应：**
```json
{
  "success": true,
  "data": {
    "taskId": 7
  }
}
```

### 4.2 获取进度

**请求：**
```
GET /api/file-import/task/{taskId}/progress
```

**响应：**
```json
{
  "success": true,
  "data": {
    "taskId": 7,
    "status": "COMPLETED",
    "totalFiles": 21,
    "processedFiles": 21,
    "totalChunks": 40,
    "progressPercent": 100,
    "currentFile": null,
    "errorMessage": null
  }
}
```

### 4.3 获取文件列表

**请求：**
```
GET /api/file-import/task/{taskId}/files?page=1&size=10&keyword=检索词&fileType=pdf
```

**响应：**
```json
{
  "success": true,
  "data": [
    {
      "id": 1,
      "fileName": "document.pdf",
      "filePath": "C:/path/to/document.pdf",
      "fileType": "pdf",
      "fileSize": 102400,
      "status": "COMPLETED",
      "chunkCount": 5
    }
  ],
  "total": 100,
  "page": 1,
  "size": 10
}
```

## 五、支持的文件类型

| 类型 | 扩展名 |
|------|--------|
| PDF | .pdf |
| Word | .doc, .docx |
| HTML | .html, .htm |
| 文本 | .txt, .md |
| 数据 | .json, .csv, .xml |
| 其他 | .rtf |

## 六、核心组件

### 6.1 后端文件

| 文件 | 说明 |
|------|------|
| `controller/FileImportController.java` | REST API 控制器 |
| `service/FileImportService.java` | 服务接口 |
| `service/impl/FileImportServiceImpl.java` | 服务实现 |
| `entity/FileImportTask.java` | 任务实体 |
| `entity/FileImportRecord.java` | 记录实体 |
| `mapper/FileImportTaskMapper.java` | 任务Mapper |
| `mapper/FileImportRecordMapper.java` | 记录Mapper |
| `dto/FileImportConfig.java` | 配置DTO |
| `dto/TaskProgress.java` | 进度DTO |

### 6.2 前端文件

| 文件 | 说明 |
|------|------|
| `pages/FileImport/FileImportPage.tsx` | 文件入库页面 |

## 七、处理流程

```
1. 创建任务
   └─ 保存配置到 file_import_task 表

2. 启动任务
   └─ 初始化 Milvus 集合（指定维度、索引类型）

3. 扫描文件
   └─ 遍历目录，为每个文件创建 file_import_record 记录

4. 异步处理每个文件：
   a. 检查去重（documents 表，按文件路径）
   b. 解析文件内容（Apache Tika）
   c. 文本分块（按 chunkSize + chunkOverlap）
   d. 调用本地 BGE 模型向量化
   e. 存储分块到 MySQL（document_chunks 表）
   f. 存储向量到 Milvus
   g. 同步写入 documents 表（统一展示）

5. 更新任务状态和进度
```

## 八、去重机制

使用文件路径检查 `documents` 表，避免重复入库：

```java
if (documentMapper.countByFilePath(record.getFilePath()) > 0) {
    record.setStatus("SKIPPED");
    record.setErrorMessage("文件已在文档库中，跳过");
    recordMapper.updateById(record);
    return;
}
```

## 九、统一文档展示

文件入库完成后，同步写入 `documents` 表，实现：
- 手动上传和批量入库的文件统一展示
- 文档管理页面（/documents）可查看所有文档
- 支持预览、删除等操作

## 十、向量模型配置

默认使用本地 BGE-small-zh-v1.5 模型：
- 模型路径：`C:/Users/longlei/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5`
- 向量维度：512
- 索引类型：IVF_FLAT

配置文件 `application.yml`：
```yaml
ai:
  models:
    embedding:
      primary: local-bge
      config:
        local:
          model-path: C:/Users/longlei/.cache/huggingface/hub/models--BAAI--bge-small-zh-v1.5
          dimension: 512
```

## 十一、前端页面

访问路径：`/file-import`

### 功能模块

1. **配置面板**
   - 任务名称
   - 扫描路径
   - 集合名称
   - 向量维度
   - 分块大小/重叠
   - 索引类型

2. **进度显示**
   - 进度条
   - 处理状态
   - 已处理/总文件数
   - 当前处理文件

3. **文件列表**
   - 搜索（文件名）
   - 筛选（文件类型）
   - 分页
   - 状态显示

4. **任务管理**
   - 开始入库
   - 暂停/继续
   - 删除任务

## 十二、状态说明

### 任务状态

| 状态 | 说明 |
|------|------|
| PENDING | 等待启动 |
| RUNNING | 运行中 |
| PAUSED | 已暂停 |
| COMPLETED | 已完成 |
| FAILED | 失败 |

### 文件状态

| 状态 | 说明 |
|------|------|
| PENDING | 等待处理 |
| PROCESSING | 处理中 |
| COMPLETED | 已完成 |
| FAILED | 处理失败 |
| SKIPPED | 已跳过（重复文件） |
