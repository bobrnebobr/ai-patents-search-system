import uuid

import aio_pika
import pytest
from aiormq.exceptions import DeliveryError
from testcontainers.community.rabbitmq import RabbitMqContainer


@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_rabbit_rejects_publish_when_bounded_queue_is_full() -> None:
    with RabbitMqContainer("rabbitmq:4.1-management-alpine") as rabbit:
        params = rabbit.get_connection_params()
        connection = await aio_pika.connect_robust(
            host=params.host,
            port=params.port,
            login=params.credentials.username,
            password=params.credentials.password,
            virtualhost=params.virtual_host,
        )
        async with connection:
            channel = await connection.channel(publisher_confirms=True)
            queue_name = f"overflow-{uuid.uuid4().hex}"
            queue = await channel.declare_queue(
                queue_name,
                durable=False,
                arguments={"x-max-length": 2, "x-overflow": "reject-publish"},
            )
            confirmations = [
                await channel.default_exchange.publish(
                    aio_pika.Message(str(number).encode()), routing_key=queue.name
                )
                for number in range(2)
            ]
            with pytest.raises(DeliveryError):
                await channel.default_exchange.publish(
                    aio_pika.Message(b"overflow"), routing_key=queue.name
                )
            assert len(confirmations) == 2
