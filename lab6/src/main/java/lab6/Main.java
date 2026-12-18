package lab6;

import dev.langchain4j.http.client.jdk.JdkHttpClient;
import dev.langchain4j.memory.ChatMemory;
import dev.langchain4j.memory.chat.MessageWindowChatMemory;
import dev.langchain4j.model.openai.OpenAiChatModel;
import dev.langchain4j.service.AiServices;

import java.net.http.HttpClient;
import java.time.Duration;

public class Main {

    public static void main(String[] args) {
        OpenAiChatModel model = OpenAiChatModel.builder()
                .baseUrl("http://localhost:8000/v1")
                .apiKey("dummy")
                .modelName("Qwen/Qwen2.5-0.5B-Instruct")
                .timeout(Duration.ofMinutes(30))
                .temperature(0.1)
                .httpClientBuilder(JdkHttpClient.builder()
                        .httpClientBuilder(HttpClient.newBuilder()
                                .version(HttpClient.Version.HTTP_1_1)))
                .logRequests(true)
                .logResponses(true)
                .build();

        ChatMemory chatMemory = MessageWindowChatMemory.withMaxMessages(10);

        Agent agent = AiServices.builder(Agent.class)
                .chatModel(model)
                .chatMemory(chatMemory)
                .tools(new UrlTool())
                .maxSequentialToolsInvocations(100)
                .build();

        UrlTool.lastBinaryMessage = null;
        String answer = agent.chat("Fetch https://example.com and describe it.");

        System.out.println("\n=== Model answer ===");
        if (UrlTool.lastBinaryMessage != null) {
            System.out.println(UrlTool.lastBinaryMessage);
        } else {
            System.out.println(answer);
        }
    }
}
