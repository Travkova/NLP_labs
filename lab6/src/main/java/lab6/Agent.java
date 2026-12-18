package lab6;

import dev.langchain4j.service.SystemMessage;

public interface Agent {

    @SystemMessage({
    "You are a helpful assistant with web browsing capabilities.",
    "When the user asks about a webpage or provides a URL:",
    "1. Call fetchURL with the exact URL provided",
    "2. Wait for the content",
    "3. Summarize or answer based on the content",
    "If fetchURL returns 'binary file', tell the user to provide a text URL.",
    "Always reply in the same language as the user's message."
})
    String chat(String userMessage);
}
