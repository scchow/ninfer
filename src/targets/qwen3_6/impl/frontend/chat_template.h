#pragma once

#include "targets/qwen3_6/impl/frontend/tokenizer.h"

#include <ninfer/targets/qwen3_6/prepared_prompt.h>
#include <ninfer/types.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::targets::qwen3_6::frontend_internal {

inline constexpr std::string_view kCanonicalReasoningCloseSerialization = "\n</think>\n\n";

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

enum class ChatPartKind {
    Text,
    Image,
    Video,
};

enum class Modality : std::uint8_t {
    Image = 1,
    Video = 2,
};

struct MediaPlaceholderByteSpec {
    ByteSpan bytes;
    Modality modality      = Modality::Image;
    std::size_t item_index = 0;
};

struct MediaTokenRunByteSpec {
    ByteSpan bytes;
    Modality modality       = Modality::Image;
    std::size_t item_index  = 0;
    std::size_t frame_index = 0;
};

struct RenderedFragment {
    std::string text;
    std::vector<ByteSpan> literal_spans;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
};

struct MediaData {
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
    ImageResizePolicy image_resize_policy = ImageResizePolicy::Downsize;
};

struct ChatPart {
    ChatPartKind kind = ChatPartKind::Text;
    std::string text;
    MediaData media;

    static ChatPart text_part(std::string value) {
        ChatPart part;
        part.text = std::move(value);
        return part;
    }

    static ChatPart image(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Image;
        part.media = std::move(value);
        return part;
    }

    static ChatPart video(MediaData value) {
        ChatPart part;
        part.kind  = ChatPartKind::Video;
        part.media = std::move(value);
        return part;
    }
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<ChatPart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;

    [[nodiscard]] bool has_media() const noexcept;
    [[nodiscard]] RenderedFragment
    rendered_content(bool add_vision_id = false, int* image_count = nullptr,
                     int* video_count = nullptr, std::size_t* media_count = nullptr,
                     std::vector<std::size_t>* part_boundaries = nullptr) const;
};

struct ChatRenderOptions {
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    // Internal renderer control used by frontend qualification. Product PromptInput always
    // selects either a new assistant turn or continuation of the final assistant.
    bool add_generation_prompt = true;
    bool enable_thinking       = true;
    std::optional<ReasoningEffort> reasoning_effort;
    std::optional<bool> preserve_thinking;
    bool add_vision_id = false;
    std::vector<std::string> tool_jsons;
    std::vector<PromptCacheMarker> cache_markers;
    ChatStyle chat_style = ChatStyle::Default;
};

struct RewriteCheckpointByteSpec {
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::size_t offset         = 0;
};

struct RenderedChat {
    std::string text;
    std::vector<ByteSpan> literal_spans;
    std::vector<MediaPlaceholderByteSpec> media_placeholders;
    std::vector<MediaTokenRunByteSpec> media_token_runs;
    std::optional<RewriteCheckpointByteSpec> rewrite_checkpoint;
    std::vector<std::size_t> rewrite_execution_boundaries;
    // Index n is the exact byte frontier after serializing the first n input messages. A missing
    // value means the template has no independent boundary there (for example, before a leading
    // instruction message folded into the system preamble).
    std::vector<std::optional<std::size_t>> message_boundaries;
    // One rendered byte boundary per requested cache marker.
    std::vector<std::optional<std::size_t>> cache_boundaries;
};

enum class ChatTemplateSemantics : std::uint8_t {
    ThinkingToggle,
    ReasoningEffort,
};

// Sharp v22.1 chat-style terseness instruction, appended to the leading system
// content by the Sharp overlay. Exposed so tests can reference the production
// constant instead of duplicating the string. Verbatim from Sharp v22.1
// chat_template.jinja (_terse block); preserves the nuanced contract that
// strips filler/preamble/transitions but never drops correctness, caveats,
// or uncertainty for brevity.
inline constexpr std::string_view kSharpV22_1TerseInstruction =
    "Answer directly, after thinking. Lead with the answer, then only what it needs to be "
    "correct and usable.\n"
    "Never: open with preamble or pleasantries; restate the question; add filler transitions; "
    "hedge with niceties; or repeat a point you've already made.\n"
    "Always: keep essential steps, caveats, uncertainties, and specifics \u2014 never drop "
    "correctness or a needed warning for brevity. Keep the final answer lean. Use the least "
    "structure that conveys it (plain prose when short; lists or code only when they earn their "
    "place). If genuinely uncertain, say so and explain why \u2014 never omit uncertainty for the "
    "sake of brevity.\n"
    "If a user request is genuinely ambiguous, ask a sharp question, don't guess.";

class CompiledChatTemplate {
public:
    [[nodiscard]] static CompiledChatTemplate resolve(std::string_view source);

    // Sharp v22.1 chat-style overlay: same compiled template, but the resulting RenderedChat
    // is annotated with the Sharp v22.1 terseness instruction and a Medium default reasoning
    // effort. Implemented as a post-render annotation; the official .ninfer artifact and its
    // embedded chat_template.jinja digest are untouched.
    [[nodiscard]] static CompiledChatTemplate
    resolve(std::string_view source, ninfer::ChatStyle chat_style);

    [[nodiscard]] ninfer::ChatStyle chat_style() const noexcept { return chat_style_; }
    [[nodiscard]] bool is_sharp_v22_1() const noexcept {
        return chat_style_ == ninfer::ChatStyle::SharpV22_1;
    }

    [[nodiscard]] PromptCapabilities capabilities() const noexcept;
    [[nodiscard]] RenderedChat render(const std::vector<ChatMessage>& messages,
                                      ChatRenderOptions options = {}) const;

private:
    explicit CompiledChatTemplate(ChatTemplateSemantics semantics, ninfer::ChatStyle chat_style) noexcept
        : semantics_(semantics), chat_style_(chat_style) {}

    ChatTemplateSemantics semantics_;
    ninfer::ChatStyle     chat_style_;
};

} // namespace ninfer::targets::qwen3_6::frontend_internal
