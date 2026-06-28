# Docker 快速启动指南

## 一键启动

```bash
# 启动所有服务（Milvus + MySQL + standard-rag）
docker-compose up -d

# 查看服务状态
docker-compose ps

# 查看日志
docker-compose logs -f stdrag
```

## 服务地址

- **Web 界面**: http://localhost:8001
- **API 文档**: http://localhost:8001/docs (Swagger UI)
- **Milvus**: localhost:19530
- **MySQL**: localhost:3306 (用户: root, 密码: root)

## 配置说明

默认使用 Docker 内置配置 (`configs/docker.yaml`)，如果需要自定义配置：

1. 创建 `config.yaml` 文件（参考 `configs/docker.yaml` 格式）
2. 在 `docker-compose.yaml` 中已自动挂载 `config.yaml`
3. 如需配置 LLM，在 `config.yaml` 中设置：

```yaml
llm:
  provider: openai_compat
  model: deepseek-v3
  base_url: https://api.deepseek.com/v1
  api_key: your-api-key
```

## 常用命令

```bash
# 停止所有服务
docker-compose down

# 重启服务
docker-compose restart stdrag

# 清理数据（危险操作）
docker-compose down -v

# 重新构建镜像
docker-compose build --no-cache stdrag
```

## 模型文件

项目已包含 `bge-small-zh-v1.5` 模型在 `models/` 目录下，Docker 镜像会自动加载。

## 数据持久化

- Milvus 数据: `milvus_data` volume
- MySQL 数据: `mysql_data` volume
- 上传文件: `./uploads` 目录挂载