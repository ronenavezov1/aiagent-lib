package com.aiagent.lib.llm

import com.aiagent.lib.agent.AgentCapability
import com.aiagent.lib.agent.AgentHistory
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.add
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.time.Duration

/**
 * מימוש מקומי של [LlmClient] — מודל שרץ אצלך דרך Ollama (`/api/chat`): על המחשב הזה, או
 * על מחשב אחר ברשת הביתית. הרשת דרך OkHttp, כי `java.net.http` לא קיים באנדרואיד.
 *
 * 1. **רק FAST.** מודל מקומי (למשל `gemma4:12b`) לא מספיק חכם ל-SMART —
 *    סוכן שמבקש SMART מקבל שגיאה ברורה, ולא מודל טיפש בשקט.
 *
 * 2. **לא כל מודל תומך בכלים.** מודל בלי תמיכה מחזיר 400 ברגע שנשלחות לו
 *    יכולות. סוכן בלי יכולות עובד עם כל מודל.
 *
 * 3. **בלי מזהי כלים.** תוצאה מוצמדת לקריאה לפי `tool_name`.
 *
 * 4. **בלי חשיבה.** מודלים שיודעים לחשוב חושבים ב-Ollama כברירת מחדל. זה FAST — מבקשים
 *    שלא. מודל שלא יודע לחשוב מתעלם מזה.
 *
 * @param fastModel השם ב-Ollama, למשל `gemma4:12b` (`ollama list`).
 * @param baseUrl   הכתובת של Ollama, למשל `http://192.168.0.10:11434`.
 * @param timeout   מודל מקומי על מעבד יכול לחשוב דקות, לא שניות.
 */
class LocalLlmClient(
    private val fastModel: String,
    baseUrl: String = "http://localhost:11434",
    timeout: Duration = Duration.ofMinutes(5),
    retry: RetryPolicy = RetryPolicy(),
) : BaseLlmClient("Local (Ollama)", retry = retry) {

    override fun modelNameFor(tier: ModelTier): String = when (tier) {
        ModelTier.FAST -> fastModel
        ModelTier.SMART -> throw IllegalArgumentException("למודל מקומי יש רק FAST. לסוכן שצריך SMART — Claude.")
    }

    private val chatUrl = baseUrl.trimEnd('/') + "/api/chat"

    // מחשב כבוי מתגלה תוך 5 שניות; תשובה — עד [timeout]. ברירת המחדל של OkHttp לקריאה היא 10 שניות.
    private val http = OkHttpClient.Builder()
        .connectTimeout(Duration.ofSeconds(5))
        .readTimeout(timeout)
        .callTimeout(timeout)
        .build()

    override fun buildRequestPayload(
        system: String,
        history: List<AgentHistory>,
        capabilities: List<AgentCapability>,
        tier: ModelTier,
    ): Any = OllamaRequest(
        model = modelNameFor(tier),
        messages = listOf(OllamaMessage("system", system)) + toMessages(history),
        tools = capabilities.map(::toTool).ifEmpty { null },
    )

    @Throws(LlmSendException::class)
    override suspend fun executeNetworkCall(agentId: String, payload: Any): LlmResponse {
        val request = Request.Builder()
            .url(chatUrl)
            .post(json.encodeToString(payload as OllamaRequest).toRequestBody(JSON_TYPE))
            .build()

        val (status, body) = send(request)
        if (status != 200) throw LocalLlmException(status, errorOf(body))

        val answer = json.decodeFromString<OllamaResponse>(body)
        val funcCalls = answer.message.toolCalls.orEmpty().map { call ->
            FunctionCall(call.function.name, call.function.arguments.mapValues { (_, v) -> (v as? JsonPrimitive)?.content ?: v.toString() })
        }
        return LlmResponse(
            textReply = if (funcCalls.isEmpty()) answer.message.content.takeIf { it.isNotBlank() } else null,
            functionCalls = funcCalls,
            inputTokens = answer.promptEvalCount,
            outputTokens = answer.evalCount,
        )
    }

    /** OkHttp מחכה ב-thread משלו, והקורוטינה לא תופסת אחד. ביטול הקורוטינה סוגר את הבקשה — והמודל מפסיק לעבוד. */
    private suspend fun send(request: Request): Pair<Int, String> = suspendCancellableCoroutine { continuation ->
        val call = http.newCall(request)
        continuation.invokeOnCancellation { call.cancel() }
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                continuation.resumeWith(Result.failure(e))
            }

            override fun onResponse(call: Call, response: Response) {
                continuation.resumeWith(runCatching { response.use { it.code to it.body?.string().orEmpty() } })
            }
        })
    }

    /** 4xx מ-Ollama: מודל שלא קיים, או מודל שלא תומך בכלים. ניסיון חוזר לא ישנה את זה. */
    override fun isPermanent(e: Exception): Boolean =
        if (e is LocalLlmException) e.status in 400..499 else super.isPermanent(e)

    // ------------------------------------------------------------
    //  היסטוריה → הודעות
    // ------------------------------------------------------------
    private fun toMessages(history: List<AgentHistory>): List<OllamaMessage> {
        val result = mutableListOf<OllamaMessage>()

        var i = 0
        while (i < history.size) {
            when (val action = history[i]) {

                is AgentHistory.UserInput -> {
                    result += OllamaMessage("user", action.text); i++
                }

                is AgentHistory.AiResponse -> {
                    result += OllamaMessage("assistant", action.text); i++
                }

                // קריאות רצופות הן תור אחד של המודל.
                is AgentHistory.ToolCallRequest -> {
                    val calls = mutableListOf<OllamaToolCall>()
                    while (i < history.size && history[i] is AgentHistory.ToolCallRequest) {
                        val call = history[i] as AgentHistory.ToolCallRequest
                        val args = JsonObject(call.arguments.mapValues { (_, v) -> JsonPrimitive(v.toString()) })
                        calls += OllamaToolCall(OllamaFunctionCall(call.toolName, args))
                        i++
                    }
                    result += OllamaMessage("assistant", toolCalls = calls)
                }

                // כל תוצאה היא הודעת tool נפרדת.
                is AgentHistory.ToolExecutionResult -> {
                    result += OllamaMessage("tool", action.resultData, toolName = action.toolName); i++
                }

                // אירוע מערכת — פנימי, לא נשלח למודל.
                is AgentHistory.SystemEvent -> i++

                // סיכום — נשלח כתור user, כדי שהמודל יבין שזה הקשר דחוס ולא שאלה חיה.
                is AgentHistory.Summary -> {
                    result += OllamaMessage("user", "סיכום השיחה עד כה (הקשר דחוס):\n${action.text}"); i++
                }
            }
        }
        return result
    }

    private fun toTool(cap: AgentCapability) = OllamaTool(
        function = OllamaFunction(
            name = cap.name,
            description = cap.description,
            parameters = buildJsonObject {
                put("type", "object")
                putJsonObject("properties") {
                    cap.parameters.forEach { (name, description) ->
                        putJsonObject(name) {
                            put("type", "string")
                            put("description", description)
                        }
                    }
                }
                putJsonArray("required") { cap.parameters.keys.forEach { add(it) } }
            },
        )
    )

    /** Ollama מחזירה שגיאות כ-{"error": "..."}. */
    private fun errorOf(body: String): String =
        runCatching { json.parseToJsonElement(body).jsonObject["error"]!!.jsonPrimitive.content }.getOrDefault(body)

    private companion object {
        val JSON_TYPE = "application/json; charset=utf-8".toMediaType()

        val json = Json {
            ignoreUnknownKeys = true
            encodeDefaults = true // "stream": false ו-"type": "function" חייבים להישלח
            explicitNulls = false // שדות ריקים לא נשלחים בכלל
        }
    }
}

class LocalLlmException(val status: Int, message: String) : Exception("Ollama $status: $message")

// ------------------------------------------------------------
//  הפורמט של /api/chat
// ------------------------------------------------------------

@Serializable
private data class OllamaRequest(
    val model: String,
    val messages: List<OllamaMessage>,
    val tools: List<OllamaTool>? = null,
    val stream: Boolean = false,
    val think: Boolean = false,
)

@Serializable
private data class OllamaMessage(
    val role: String,
    val content: String = "",
    @SerialName("tool_calls") val toolCalls: List<OllamaToolCall>? = null,
    @SerialName("tool_name") val toolName: String? = null,
)

@Serializable
private data class OllamaToolCall(val function: OllamaFunctionCall)

@Serializable
private data class OllamaFunctionCall(val name: String, val arguments: JsonObject)

@Serializable
private data class OllamaTool(val type: String = "function", val function: OllamaFunction)

@Serializable
private data class OllamaFunction(val name: String, val description: String, val parameters: JsonObject)

@Serializable
private data class OllamaResponse(
    val message: OllamaMessage,
    @SerialName("prompt_eval_count") val promptEvalCount: Int = 0,
    @SerialName("eval_count") val evalCount: Int = 0,
)
