"""
Клиент для работы с векторной базой данных Pinecone.

Модуль содержит класс PineconeClient с методами подключения,
записи, чтения, поиска и удаления векторов.
"""

import os
import sys
from typing import Any, Dict, List, Optional, cast

from dotenv import load_dotenv
from openai import OpenAI
from pinecone import Pinecone
import httpx

# Загрузка переменных окружения из файла .env
load_dotenv()


def create_embedding(
    text: str,
    model: str = "text-embedding-3-small",
    dimensions: Optional[int] = None,
) -> List[float]:
    """
    Создаёт эмбеддинг для текста через OpenAI API.

    Аргументы:
        text (str): Текст для преобразования в вектор.
        model (str): Модель эмбеддингов.
        dimensions (Optional[int]): Желаемая размерность вектора.
            Если не указана, используется стандартная для модели.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.proxyapi.ru/openai/v1")

    if not api_key:
        raise ValueError("Не задан OPENAI_API_KEY")

    http_client = httpx.Client(trust_env=False)
    client = OpenAI(api_key=api_key, base_url=base_url, http_client=http_client)
    params: Dict[str, Any] = {"input": text, "model": model}
    if dimensions is not None:
        params["dimensions"] = dimensions

    response = client.embeddings.create(**params)
    return response.data[0].embedding


class PineconeClient:
    """Клиент для работы с векторной базой данных Pinecone."""

    _api_key: str
    _index_name: str
    _клиент: Pinecone
    _индекс: Optional[Any]

    def __init__(
        self,
        api_key: str | None = None,
        index_name: str | None = None,
    ) -> None:
        """
        Инициализирует подключение к Pinecone.

        Аргументы:
            api_key (str, необязательный): API-ключ Pinecone. Если не указан,
                берётся из переменной окружения PINECONE_API_KEY.
            index_name (str, необязательный): Имя индекса. Если не указано,
                берётся из переменной окружения PINECONE_INDEX_NAME.

        Исключения:
            ValueError: Если api_key или index_name не заданы.
        """
        api_key_value = api_key or os.getenv("PINECONE_API_KEY")
        index_name_value = index_name or os.getenv("PINECONE_INDEX_NAME")

        if not api_key_value:
            raise ValueError("Не задан PINECONE_API_KEY")
        if not index_name_value:
            raise ValueError("Не задан PINECONE_INDEX_NAME")

        self._api_key: str = api_key_value
        self._index_name: str = index_name_value
        self._клиент = Pinecone(api_key=self._api_key)
        self._индекс: Optional[Any] = None

    def _get_index(self) -> Any:
        if self._индекс is None:
            self._индекс = self._клиент.Index(self._index_name)
        return self._индекс

    def create_index(
        self,
        dimension: int = 1536,
        metric: str = "cosine",
        spec: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Создаёт индекс в Pinecone, если он ещё не существует.

        Аргументы:
            dimension (int): Размерность векторов.
            metric (str): Метрика сходства (по умолчанию cosine).
            spec (Optional[Dict[str, Any]]): Спецификация индекса.
                Если не указана, используется серверless-спецификация.
        """
        if not self._клиент.has_index(self._index_name):
            index_spec = spec or {
                "serverless": {
                    "cloud": "aws",
                    "region": "us-east-1",
                }
            }
            self._клиент.create_index(
                name=self._index_name,
                spec=index_spec,
                dimension=dimension,
                metric=metric,
            )

        self._индекс = self._клиент.Index(self._index_name)

    def write(self, vectors: list[dict[str, Any]]) -> None:
        """
        Записывает или обновляет векторы в индексе.

        Аргументы:
            vectors (List[Dict[str, Any]]): Список векторов для записи.
                Каждый вектор должен содержать:
                - id (str): Уникальный идентификатор вектора
                - values (List[float]): Векторные значения
                - metadata (Dict[str, Any], необязательный): Метаданные вектора

        Возвращает:
            None
        """
        записи = [
            (
                элемент["id"],
                элемент["values"],
                элемент.get("metadata", {}),
            )
            for элемент in vectors
        ]
        self._get_index().upsert(vectors=записи)

    def read(self, vector_id: str) -> dict[str, Any]:
        """
        Читает вектор из индекса по идентификатору.

        Аргументы:
            vector_id (str): Идентификатор запрашиваемого вектора.

        Возвращает:
            Dict[str, Any]: Словарь с полями id, values и metadata вектора.
                Пустой словарь, если вектор не найден.
        """
        ответ = self._get_index().fetch(ids=[vector_id])
        вектор = ответ.vectors.get(vector_id)
        if вектор is None:
            return {}
        return {
            "id": вектор.id,
            "values": вектор.values,
            "metadata": вектор.metadata,
        }

    def search_vectors(
        self,
        query_vector: List[float],
        top_k: int = 10,
        include_metadata: bool = True,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Поиск похожих векторов.

        Args:
            query_vector (List[float]): Вектор запроса для поиска.
            top_k (int): Количество наиболее похожих векторов для возврата.
            include_metadata (bool): Включать ли метаданные в результат.
            filter_dict (Dict[str, Any], optional): Фильтр для поиска
                по метаданным.
        """
        ответ = self._get_index().query(
            vector=query_vector,
            top_k=top_k,
            include_metadata=include_metadata,
            filter=filter_dict,
        )
        результаты = []
        for совпадение in ответ.matches:
            элемент: Dict[str, Any] = {
                "id": совпадение.id,
                "score": совпадение.score,
            }
            if include_metadata:
                элемент["metadata"] = совпадение.metadata
            результаты.append(элемент)
        return результаты

    def delete(self, vector_id: str) -> None:
        """
        Удаляет вектор из индекса по идентификатору.

        Аргументы:
            vector_id (str): Идентификатор удаляемого вектора.

        Возвращает:
            None
        """
        self._get_index().delete(ids=[vector_id])


def _настроить_терминал() -> None:
    """Настраивает кодировку UTF-8 для корректного вывода кириллицы."""
    stdout = cast(Any, sys.stdout)
    if hasattr(stdout, "reconfigure"):
        stdout.reconfigure(encoding="utf-8")


def _вывести_вектор(вектор: dict[str, Any]) -> None:
    """Выводит данные вектора на русском языке."""
    if not вектор:
        print("Вектор не найден.")
        return
    print(f"Идентификатор: {вектор.get('id')}")
    print(f"Метаданные: {вектор.get('metadata')}")
    print(f"Размерность: {len(вектор.get('values', []))}")


def _вывести_результаты_поиска(результаты: List[Dict[str, Any]]) -> None:
    """Выводит результаты поиска на русском языке."""
    print(f"Найдено совпадений: {len(результаты)}")
    for номер, элемент in enumerate(результаты, 1):
        print(f"  {номер}. Идентификатор: {элемент.get('id')}")
        print(f"     Схожесть: {элемент.get('score')}")
        if "metadata" in элемент:
            print(f"     Метаданные: {элемент.get('metadata')}")


if __name__ == "__main__":
    _настроить_терминал()

    # Пример использования клиента PineconeClient
    клиент = PineconeClient()

    id_вектора = "example-vector-1"
    тестовый_текст = "Тестовый текст для проверки эмбеддингов"
    print("Создание индекса...")
    клиент.create_index(dimension=1536, metric="cosine")
    print("Индекс готов")

    print("Создание эмбеддинга...")
    эмбеддинг = create_embedding(
        тестовый_текст,
        model="text-embedding-3-small",
        dimensions=1536,
    )
    print(f"Размерность вектора: {len(эмбеддинг)}")

    # Запись вектора
    клиент.write([
        {
            "id": id_вектора,
            "values": эмбеддинг,
            "metadata": {"text": тестовый_текст},
        },
    ])
    print("Вектор записан")

    # Чтение вектора
    вектор = клиент.read(id_вектора)
    print("--- Чтение ---")
    _вывести_вектор(вектор)

    # Поиск похожих векторов
    результаты = клиент.search_vectors(
        query_vector=эмбеддинг,
        top_k=3,
        include_metadata=True,
    )
    print("--- Поиск ---")
    _вывести_результаты_поиска(результаты)

    # Удаление вектора
    клиент.delete(id_вектора)
    print("Вектор удалён")
