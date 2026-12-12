package com.aiagent.lib

import com.aiagent.lib.FakeServer.Reply
import com.aiagent.lib.agent.AgentConfig
import com.aiagent.lib.agent.AgentHistory
import com.aiagent.lib.agent.AiAgent
import com.aiagent.lib.llm.LlmSendException
import com.aiagent.lib.llm.LocalLlmClient
import com.aiagent.lib.llm.ModelTier
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.net.ServerSocket
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import kotlin.concurrent.thread
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertFailsWith
import kotlin.test.assertFalse
import kotlin.test.assertTrue

class LocalLlmClientTest {

    @Test
    fun `agent calls a tool and answers - full round trip`() = runBlocking {
        FakeServer(
            Reply("""{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"name":"get_weather","arguments":{"city":"תל אביב"}}}]},"prompt_eval_count":10,"eval_count":5}"""),
            Reply("""{"message":{"role":"assistant","content":"חם בתל אביב"}}"""),
        ).use { server ->
            val tool = WeatherTool()
            val agent = AiAgent(
                AgentConfig(
                    agentId = "test",
                    llmClient = LocalLlmClient(fastModel = "gemma4:12b", baseUrl = server.url),
                    systemPrompt = "אתה חזאי",
                    tools = mapOf(tool.name to tool),
                )
            )

            assertEquals("חם בתל אביב", agent.processInput("מה מזג האוויר?"))
            assertEquals(1, tool.calls)

            val first = server.requests[0].json
            assertEquals("/api/chat", server.requests[0].path)
            assertEquals("gemma4:12b", first["model"]!!.jsonPrimitive.content)
            assertEquals("false", first["think"]!!.jsonPrimitive.content)
            assertEquals("false", first["stream"]!!.jsonPrimitive.content)
            assertEquals("get_weather", first["tools"]!!.jsonArray[0].jsonObject["function"]!!.jsonObject["name"]!!.jsonPrimitive.content)

            // הסבב השני: system, user, הקריאה של המודל, ותוצאת הכלי לפי שמו.
            val messages = server.requests[1].json["messages"]!!.jsonArray.map { it.jsonObject }
            assertEquals(listOf("system", "user", "assistant", "tool"), messages.map { it["role"]!!.jsonPrimitive.content })
            assertEquals("get_weather", messages[3]["tool_name"]!!.jsonPrimitive.content)
            assertEquals("32 מעלות בתל אביב", messages[3]["content"]!!.jsonPrimitive.content)
        }
    }

    @Test
    fun `local model has no SMART tier`() {
        val client = LocalLlmClient(fastModel = "gemma4:12b")
        assertEquals("gemma4:12b", client.modelNameFor(ModelTier.FAST))
        assertFailsWith<IllegalArgumentException> { client.modelNameFor(ModelTier.SMART) }
    }

    /** הכתובת נכתבת ביד (.env): לוכסן בסוף לא שובר את הנתיב. */
    @Test
    fun `a slash at the end of the address is fine`() = runBlocking {
        FakeServer(Reply("""{"message":{"role":"assistant","content":"כחול"}}""")).use { server ->
            val client = LocalLlmClient(fastModel = "gemma4:12b", baseUrl = server.url + "/")

            val response = client.sendMessage("test", "x", listOf(AgentHistory.UserInput("צבע?")), emptyList(), ModelTier.FAST)

            assertEquals("כחול", response.textReply)
            assertEquals("/api/chat", server.requests.single().path)
        }
    }

    /** מי שוויתר לא משאיר את המודל לעבוד ברקע: השרת רואה שהלקוח ניתק. */
    @Test
    fun `cancelling the call closes the request`() = runBlocking {
        ServerSocket(0).use { server ->
            val hungUp = CountDownLatch(1)
            val arrived = CountDownLatch(1)
            thread(isDaemon = true) {
                server.accept().use { socket ->
                    val input = socket.getInputStream()
                    input.read()
                    arrived.countDown()
                    runCatching { while (input.read() != -1) Unit } // עד שהלקוח סוגר
                    hungUp.countDown()
                }
            }
            val client = LocalLlmClient(fastModel = "gemma4:12b", baseUrl = "http://127.0.0.1:${server.localPort}")

            val call = launch(Dispatchers.IO) { client.sendMessage("test", "x", listOf(AgentHistory.UserInput("hi")), emptyList(), ModelTier.FAST) }
            assertTrue(arrived.await(5, TimeUnit.SECONDS), "הבקשה לא הגיעה")
            call.cancelAndJoin()

            assertTrue(hungUp.await(2, TimeUnit.SECONDS), "הקריאה בוטלה, אבל הבקשה עדיין פתוחה")
        }
    }

    /** באנדרואיד אין java.net.http: שימוש בו מתקמפל כאן, ונופל שם. */
    @Test
    fun `nothing in the client needs java net http`() {
        val code = LocalLlmClient::class.java.getResourceAsStream("LocalLlmClient.class")!!.readBytes().toString(Charsets.ISO_8859_1)
        assertFalse("java/net/http" in code)
    }

    @Test
    fun `model without tool support fails at once`() = runBlocking {
        FakeServer(Reply("""{"error":"gemma2:27b does not support tools"}""", status = 400)).use { server ->
            val tool = WeatherTool()
            val agent = AiAgent(
                AgentConfig(
                    agentId = "test",
                    llmClient = LocalLlmClient(fastModel = "gemma4:12b", baseUrl = server.url),
                    systemPrompt = "x",
                    tools = mapOf(tool.name to tool),
                )
            )
            val error = assertFailsWith<LlmSendException> { agent.processInput("hi") }
            assertEquals("Ollama 400: gemma2:27b does not support tools", error.errorMessage)
            assertEquals(1, server.requests.size) // 4xx לא מנסים שוב
        }
    }
}
