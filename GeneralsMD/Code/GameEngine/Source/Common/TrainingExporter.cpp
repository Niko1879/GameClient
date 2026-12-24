#include "PreRTS.h"
#include "Common/TrainingExporter.h"
#include "Common/SelfPlay.h"
#include "Common/ReplayLogic.h"
#include "Common/TrainingCommands.h"
#include "Common/TrainingSightingMemory.h"
#include "Common/ActionManager.h"
#include "Common/Energy.h"
#include "Common/GlobalData.h"
#include "Common/MessageStream.h"
#include "Common/Money.h"
#include "Common/Player.h"
#include "Common/PlayerList.h"
#include "Common/PlayerTemplate.h"
#include "Common/BuildAssistant.h"
#include "Common/Recorder.h"
#include "Common/ThingTemplate.h"
#include "Common/ThingFactory.h"
#include "Common/Upgrade.h"
#include "GameLogic/GameLogic.h"
#include "GameLogic/Object.h"
#include "GameLogic/Weapon.h"
#include "GameLogic/WeaponSet.h"
#include "GameLogic/Armor.h"
#include "GameLogic/ArmorSet.h"
#include "GameLogic/PartitionManager.h"
#include "GameClient/ControlBar.h"
#include "GameClient/InGameUI.h"
#include "GameClient/Drawable.h"
#include "GameLogic/TerrainLogic.h"
#include "GameLogic/Module/AIUpdate.h"
#include "GameLogic/AI.h"
#include "GameLogic/AIStateMachine.h"
#include "GameLogic/Module/DozerAIUpdate.h"
#include "GameLogic/Module/SupplyTruckAIUpdate.h"
#include "GameLogic/Module/SupplyWarehouseDockUpdate.h"
#include "GameLogic/Module/StealthUpdate.h"
#include "GameLogic/Module/BodyModule.h"
#include "GameLogic/Module/ProductionUpdate.h"
#include "GameLogic/Module/ContainModule.h"
#include "GameLogic/Module/SpawnBehavior.h"
#include "GameLogic/Module/LifetimeUpdate.h"
#include "GameLogic/Module/PhysicsUpdate.h"
#include "GameLogic/Module/PoisonedBehavior.h"
#include "GameLogic/Module/DumbProjectileBehavior.h"
#include "GameLogic/Module/SpecialPowerModule.h"
#include "GameLogic/Module/SpecialPowerUpdateModule.h"
#include "GameLogic/Module/HackInternetAIUpdate.h"
#include "GameLogic/Module/SpecialAbilityUpdate.h"
#include "GameLogic/Module/ActiveBody.h"
#include "GameLogic/Module/CrateCollide.h"
#include "GameLogic/Module/BattlePlanUpdate.h"
#include "Common/SpecialPower.h"
#include "Common/SpecialPowerType.h"
#include "Common/GameAudio.h"
#include "Common/AudioEventInfo.h"
#include "Common/AudioEventRTS.h"
#include "GameNetwork/GeneralsOnline/json.hpp"
#include "Common/ReplaySimulation.h"
#include "GameClient/MapUtil.h"
#include "Common/TrainingBinary.h"
#include "gitinfo.h"
#include "GameLogic/AIPathfind.h"
#include "Common/CriticalSection.h"
#include <filesystem>
#include <fstream>
#include <thread>
#include <chrono>
#include <atomic>
#include <vector>
#include <iostream>
#include <memory>
#include <array>
#include <optional>
#include <sstream>
#include <cstdint>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <vector>

namespace {
// Counts allocations owned by the exporter's JSON containers and string objects.
// std::string character buffers and allocations in engine code are not included.
bool profileAllocations = false;
struct AllocationCounter { unsigned long long calls = 0, bytes = 0; };
AllocationCounter jsonAllocations;
template<class T> struct ExportAllocator {
    using value_type = T;
    ExportAllocator() = default;
    template<class U> ExportAllocator(const ExportAllocator<U> &) noexcept {}
    T *allocate(size_t count) {
        T *result = std::allocator<T>{}.allocate(count);
        if (profileAllocations) {
            ++jsonAllocations.calls;
            jsonAllocations.bytes += count * sizeof(T);
        }
        return result;
    }
    void deallocate(T *pointer, size_t count) noexcept { std::allocator<T>{}.deallocate(pointer, count); }
    template<class U> bool operator==(const ExportAllocator<U> &) const noexcept { return true; }
    template<class U> bool operator!=(const ExportAllocator<U> &) const noexcept { return false; }
};
using Json = nlohmann::basic_json<nlohmann::ordered_map, std::vector, std::string,
    bool, std::int64_t, std::uint64_t, double, ExportAllocator>;
constexpr int gridSize = 128;
std::filesystem::path outputDirectory, temporaryPath, finalPath;
std::ofstream output;
bool binaryFormat = false;
std::unique_ptr<training_binary::Writer<Json>> binaryWriter;
std::array<training_binary::Buffer, MAX_PLAYER_COUNT> pendingDirectBuffers;
// The vendored serializer supports an output adapter. Reuse both its scratch
// storage and the growing byte buffer instead of dump()'s per-record objects.
struct RecordWriter {
    std::string bytes;
    nlohmann::detail::serializer<Json> serializer;
    RecordWriter() : serializer(nlohmann::detail::output_adapter<char>(bytes), ' ', Json::error_handler_t::replace) {
        bytes.reserve(64*1024);
    }
};
std::unique_ptr<RecordWriter> recordWriter;
Json pendingHeader;
int intervalMilliseconds = 100;
bool active = false, failed = false, mapWritten = false;
// Scheduled quiet capture (binary only): a preparation controller on stdin/stdout
// names the quiet cadence frames its event schedule can select. Other quiet rows
// keep their metadata and sighting-memory updates but omit the observation.
// Command rows and each player's first row always carry an observation.
bool scheduledQuietCapture = false;
// -trainingAllPlayers: export every playable player, not only the China factions. For the belief network's
// labels (29 Nov 2026): each player's own observation is the ground truth of what the opponent cannot see.
// The header's controlled_faction is then "all", which the policy pipeline's China checks reject.
bool allPlayersExport = false;
bool replayServer = false;
// Live export (self-play reset's "export", 9 Dec 2026): the replay export's capture run inside the game that records
// the replay, so RL games need no export playback. Same capture as a playback of that replay (binary, 100 ms,
// scheduled quiet capture, fast placement, the same players), in its own context (ExportContext, liveExports):
// the live loop's looks must not touch the export's sighting memory, arms catalogue or validations. The capture
// controller's answer is always "no quiet frames" (scripts/scheduled_capture.py), so live asks nobody.
bool liveExport = false;
struct QuietDirective {
    bool current = false;            // until a command row, or the last of `frames` has passed
    std::vector<unsigned> frames;    // quiet frames, from the sync frame on, that need one
    unsigned earliest = 0;           // no later schedule state can select a quiet frame before this
};
std::array<QuietDirective, MAX_PLAYER_COUNT> quietDirectives;
bool fullPlacementMask = false;
// Keep the pre-command observation until dispatch supplies the actual result.
// Raw messages stay intact for independent replay-command reconciliation.
std::array<Json, MAX_PLAYER_COUNT> pendingSamples;
std::array<unsigned, MAX_PLAYER_COUNT> pendingPlayers;
size_t pendingCount = 0;
std::vector<std::pair<const GameMessage *, std::pair<size_t, size_t>>> pendingBuildCommands;
// Commands resolved at dispatch against the real selection (training_commands).
std::vector<std::pair<const GameMessage *, std::pair<size_t, size_t>>> pendingResolvedCommands;
unsigned samples = 0, commands = 0, waitSamples = 0;
unsigned crcMessages = 0;
struct Sighting : training_sightings::Flags {
    Json value;
    const ThingTemplate *type = nullptr;
};
using Sightings = std::vector<Sighting>;
std::array<Sightings, MAX_PLAYER_COUNT> sightings;
std::array<unsigned, MAX_PLAYER_COUNT> observedSightingRemovals{}, temporarySightingsForgotten{};
std::array<std::optional<unsigned>, MAX_PLAYER_COUNT> lastSample, lastCommand;
std::array<Json, MAX_PLAYER_COUNT> submissions, validations;
std::array<Json, MAX_PLAYER_COUNT> liveObservations;
// Live self-play's binary observations (TrainingObservationBinary): one GOBS1 stream per episode, its string and
// field-layout dictionaries growing across looks as in an export file.
std::ostringstream liveBinaryStream;
std::unique_ptr<training_binary::Writer<Json>> liveBinaryWriter;
training_binary::Buffer liveBinaryBuffer;
std::array<std::vector<unsigned>, MAX_PLAYER_COUNT> replaySelection;
std::array<std::array<std::vector<unsigned>, 10>, MAX_PLAYER_COUNT> replayTeams;
constexpr double placementTau = 6.2831853071795864769;

// Opt-in host timings; never serialized into policy observations or CRC state.
enum ExportScope { EXPORT_CAPTURE, EXPORT_OBSERVATION, EXPORT_ENTITY, EXPORT_TASK,
    EXPORT_DOCK, EXPORT_RESUME, EXPORT_PLACEMENT, EXPORT_JSON_WRITE,
    EXPORT_PLACEMENT_OVERLAP, EXPORT_PLACEMENT_PATH, EXPORT_PLACEMENT_TERRAIN,
    EXPORT_COMMAND_SET, EXPORT_DOCK_SCAN, EXPORT_JSON_DUMP, EXPORT_STREAM_WRITE,
    EXPORT_TASK_DEFAULTS, EXPORT_ENTITY_BASE, EXPORT_CAPABILITIES, EXPORT_ENTITY_LINKS,
    EXPORT_PRODUCTION, EXPORT_MENUS, EXPORT_SIGHTING_FLAGS, EXPORT_WORLD_SCAN,
    EXPORT_SIGHTING_COPY, EXPORT_VISIBILITY_GRID, EXPORT_OBSERVATION_ASSEMBLY,
    EXPORT_VISIBILITY_CHECK, EXPORT_ACTIONS, EXPORT_SAMPLE_ASSEMBLY,
    EXPORT_RECORD_DESTROY, EXPORT_DIRECT_OBSERVATION, EXPORT_DIRECT_ENTITY, EXPORT_DIRECT_TASK, EXPORT_COMMANDS,
    EXPORT_COMMAND_BUTTONS, EXPORT_COMMAND_OBJECT_TARGETS, EXPORT_COMMAND_TARGETS, EXPORT_SCOPES };
bool profileExport = false;
struct ScopeCounter { double seconds = 0; unsigned long long calls = 0; };
ScopeCounter exportCounters[EXPORT_SCOPES];
std::chrono::steady_clock::time_point exportStarted;
class ExportTimer {
    ExportScope scope;
    std::chrono::steady_clock::time_point started;
public:
    explicit ExportTimer(ExportScope value) : scope(value) {
        if (profileExport) started = std::chrono::steady_clock::now();
    }
    void stop() {
        if (profileExport && scope != EXPORT_SCOPES) {
            exportCounters[scope].seconds += std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
            ++exportCounters[scope].calls;
            scope = EXPORT_SCOPES;
        }
    }
    ~ExportTimer() { stop(); }
};

Json reservedObject(size_t fields)
{
    Json result = Json::object();
    // ordered_json uses vector<pair<const string, Json>>. Growing it after
    // inserting a nested value can copy that entire value on this toolchain.
    result.get_ref<Json::object_t &>().reserve(fields);
    return result;
}

Json templateCatalog();
Json templateInfo();
Json observationPolicy();

size_t templateCount()
{
    size_t count = 0;
    for (const ThingTemplate *t = TheThingFactory->firstTemplate(); t; t = t->friend_getNextTemplate()) ++count;
    return count;
}

Json reservedArray(size_t elements)
{
    Json result = Json::array();
    result.get_ref<Json::array_t &>().reserve(elements);
    return result;
}

template<class String> void setString(Json &value, const String &text)
{
    if (value.is_string()) {
        auto &stored = value.get_ref<std::string &>();
        if (stored != text) stored = text;
    } else value = text;
}

Json &arraySlot(Json &array, size_t index)
{
    if (!array.is_array()) array = Json::array();
    auto &items = array.get_ref<Json::array_t &>();
    if (index >= items.size()) items.resize(index+1);
    return items[index];
}

void reuseJson(Json &destination, const Json &source)
{
    if (&destination == &source) return;
    if (source.is_string()) {
        setString(destination, source.get_ref<const std::string &>());
    } else if (source.is_array()) {
        if (!destination.is_array()) destination = reservedArray(source.size());
        auto &items = destination.get_ref<Json::array_t &>();
        items.resize(source.size());
        for (size_t i = 0; i < items.size(); ++i) reuseJson(items[i], source[i]);
    } else if (source.is_object() && destination.is_object() && source.size() == destination.size()) {
        const auto &values = source.get_ref<const Json::object_t &>();
        auto &items = destination.get_ref<Json::object_t &>();
        auto item = items.begin();
        for (const auto &value : values) if ((item++)->first != value.first) {
            destination = source;
            return;
        }
        item = items.begin();
        for (const auto &value : values) reuseJson((item++)->second, value.second);
    } else destination = source;
}

Json taskStatus(const char *status, Json result = Json())
{
    if (!result.is_object()) result = reservedObject(2);
    result.erase("id");
    setString(result["status"], status);
    return result;
}

Json placementGrid(int player, unsigned builderID, const std::string &name, int angleIndex, int bins)
{
    ExportTimer timer(EXPORT_PLACEMENT);
    if (bins < 16 || bins > 512 || (bins & (bins-1)) || angleIndex < 0 || angleIndex >= 16)
        throw std::runtime_error("Unsupported placement grid/angle");
    Object *builder = TheGameLogic->findObjectByID(static_cast<ObjectID>(builderID));
    Player *owner = ThePlayerList->getNthPlayer(player);
    const ThingTemplate *what = TheThingFactory->findTemplate(name.c_str(), FALSE);
    if (!builder || builder->getControllingPlayer() != owner || builder->isEffectivelyDead() || !what)
        throw std::runtime_error("Unknown owned builder/template");
    const CommandSet *set = TheControlBar->findCommandSet(builder->getCommandSetString());
    bool offered = false;
    if (set) for (int i = 0; i < MAX_COMMANDS_PER_SET; ++i) {
        const CommandButton *button = set->getCommandButton(i);
        if (button && button->getCommandType() == GUI_COMMAND_DOZER_CONSTRUCT && button->getThingTemplate() == what)
            offered = true;
    }
    if (!offered) throw std::runtime_error("Builder does not offer this building");
    const auto start = std::chrono::steady_clock::now();
    Region3D bounds; TheTerrainLogic->getExtent(&bounds);
    const float angle = placementTau * angleIndex/16;
    const unsigned options = BuildAssistant::TERRAIN_RESTRICTIONS | BuildAssistant::NO_OBJECT_OVERLAP | BuildAssistant::CLEAR_PATH
        | BuildAssistant::SHROUD_REVEALED | BuildAssistant::OBSERVED_PLACEMENT_PREVIEW
        | BuildAssistant::NO_PLACEMENT_FEEDBACK;
    static std::vector<unsigned char> packed;
    packed.assign((bins*bins+7)/8, 0);
    unsigned legal = 0;
    for (int y = 0; y < bins; ++y) for (int x = 0; x < bins; ++x) {
        Coord3D p;
        p.x = static_cast<float>(bounds.lo.x+(x+.5)*(static_cast<double>(bounds.hi.x)-bounds.lo.x)/bins);
        p.y = static_cast<float>(bounds.lo.y+(y+.5)*(static_cast<double>(bounds.hi.y)-bounds.lo.y)/bins);
        p.z = TheTerrainLogic->getGroundHeight(p.x, p.y);
        if (TheBuildAssistant->isLocationLegalToBuild(&p, what, angle, options, builder, nullptr) == LBC_OK) {
            const int index = y*bins+x; packed[index/8] |= 1 << (index%8); ++legal;
        }
    }
    const char hex[] = "0123456789abcdef";
    std::string mask; mask.reserve(packed.size()*2);
    for (unsigned char value : packed) { mask += hex[value >> 4]; mask += hex[value & 15]; }
    Json result = reservedObject(12);
    result["schema"] = 1;
    result["builder"] = builderID;
    result["template"] = name;
    result["angle_index"] = angleIndex;
    result["angle_bins"] = 16;
    result["bins"] = bins;
    result["mask_hex"] = std::move(mask);
    result["legal_sites"] = legal;
    result["frame"] = TheGameLogic->getFrame();
    result["seconds"] = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    result["path_check"] = "per-builder terrain-only UI reachability; hidden structures ignored";
    return result;
}

Json replayPlacements(int player, const Json &actions)
{
    Json result = Json::array();
    auto &selected = replaySelection[player];
    auto &teams = replayTeams[player];
    auto owned = [player](unsigned id) {
        Object *object = TheGameLogic->findObjectByID(static_cast<ObjectID>(id));
        return object && !object->isEffectivelyDead() && object->getControllingPlayer() == ThePlayerList->getNthPlayer(player);
    };
    for (const Json &action : actions) {
        const std::string &name = action["name"].get_ref<const std::string &>();
        const Json &args = action["arguments"];
        if (name == "MSG_DESTROY_SELECTED_GROUP") { selected.clear(); continue; }
        if (name == "MSG_CREATE_SELECTED_GROUP" || name == "MSG_CREATE_SELECTED_GROUP_NO_SOUND") {
            if (args[0]["value"].get<bool>()) selected.clear();
            for (size_t i = 1; i < args.size(); ++i) {
                const unsigned id = args[i]["value"];
                if (std::find(selected.begin(), selected.end(), id) == selected.end()) selected.push_back(id);
            }
        } else if (name == "MSG_REMOVE_FROM_SELECTED_GROUP") {
            for (const Json &arg : args) {
                const unsigned id = arg["value"];
                selected.erase(std::remove(selected.begin(), selected.end(), id), selected.end());
            }
        } else if (!name.empty() && name.back() >= '0' && name.back() <= '9'
            && (name.find("MSG_CREATE_TEAM") == 0 || name.find("MSG_SELECT_TEAM") == 0 || name.find("MSG_ADD_TEAM") == 0)) {
            const int index = name.back()-'0';
            if (name.find("MSG_CREATE_TEAM") == 0) {
                teams[index].clear();
                for (const Json &arg : args) if (owned(arg["value"].get<unsigned>())) {
                    const unsigned id = arg["value"];
                    for (auto &team : teams) team.erase(std::remove(team.begin(), team.end(), id), team.end());
                    teams[index].push_back(id);
                }
            } else if (name.find("MSG_SELECT_TEAM") == 0) selected = teams[index];
            else for (unsigned id : teams[index]) if (std::find(selected.begin(), selected.end(), id) == selected.end()) selected.push_back(id);
        } else if (name == "MSG_DOZER_CONSTRUCT") {
            unsigned builderID = 0, builderCount = 0;
            for (unsigned id : selected) if (owned(id)) { builderID = id; ++builderCount; }
            if (builderCount != 1) continue; // The Python adapter also excludes this batch.
            const ThingTemplate *what = TheThingFactory->findByTemplateID(args[0]["value"].get<unsigned short>());
            if (!what) continue;
            const float rawAngle = args[2]["value"];
            const int angle = (static_cast<int>(std::nearbyint(rawAngle/placementTau*16))%16+16)%16;
            Json grid = placementGrid(player, builderID, what->getName().str(), angle, 256);
            Object *builder = TheGameLogic->findObjectByID(static_cast<ObjectID>(builderID));
            Coord3D original; original.x = args[1]["value"][0]; original.y = args[1]["value"][1];
            original.z = TheTerrainLogic->getGroundHeight(original.x, original.y);
            Region3D bounds; TheTerrainLogic->getExtent(&bounds);
            const unsigned options = BuildAssistant::TERRAIN_RESTRICTIONS | BuildAssistant::NO_OBJECT_OVERLAP
                | BuildAssistant::SHROUD_REVEALED | BuildAssistant::CLEAR_PATH | BuildAssistant::NO_PLACEMENT_FEEDBACK;
            Json audit = {{"original", static_cast<int>(TheBuildAssistant->isLocationLegalToBuild(
                &original, what, rawAngle, options, builder, nullptr))}};
            for (int resolution : {256, 512}) {
                Coord3D quantized = original;
                const int x = std::max(0, std::min(resolution-1, static_cast<int>((original.x-bounds.lo.x)/(bounds.hi.x-bounds.lo.x)*resolution)));
                const int y = std::max(0, std::min(resolution-1, static_cast<int>((original.y-bounds.lo.y)/(bounds.hi.y-bounds.lo.y)*resolution)));
                quantized.x = static_cast<float>(bounds.lo.x+(x+.5)*(static_cast<double>(bounds.hi.x)-bounds.lo.x)/resolution);
                quantized.y = static_cast<float>(bounds.lo.y+(y+.5)*(static_cast<double>(bounds.hi.y)-bounds.lo.y)/resolution);
                quantized.z = TheTerrainLogic->getGroundHeight(quantized.x, quantized.y);
                audit[std::to_string(resolution)] = {
                    {"position_only", static_cast<int>(TheBuildAssistant->isLocationLegalToBuild(&quantized, what, rawAngle, options, builder, nullptr))},
                    {"position_and_angle", static_cast<int>(TheBuildAssistant->isLocationLegalToBuild(&quantized, what, angle*placementTau/16, options, builder, nullptr))}};
            }
            audit["angle_only"] = static_cast<int>(TheBuildAssistant->isLocationLegalToBuild(&original, what, angle*placementTau/16, options, builder, nullptr));
            grid["round_trip_audit"] = audit; // Diagnostics only; never a neural input.
            result.push_back(grid);
        }
    }
    return result;
}

void write(const Json &record, const training_binary::Buffer *prepared = nullptr)
{
    ExportTimer timer(EXPORT_JSON_WRITE);
    if (binaryFormat) {
        binaryWriter->write(record, prepared);
        return;
    }
    if (!recordWriter) recordWriter = std::make_unique<RecordWriter>();
    std::string &serialized = recordWriter->bytes;
    serialized.clear();
    {
        ExportTimer timer(EXPORT_JSON_DUMP);
        recordWriter->serializer.dump(record, false, false, 0);
    }
    {
        ExportTimer timer(EXPORT_STREAM_WRITE);
        output << serialized << '\n';
    }
    if (!output) throw std::runtime_error("Cannot write training export");
}

void flushSamples()
{
    bool observedRow = false;
    for (size_t i = 0; i < pendingCount; ++i) {
        const auto player = pendingPlayers[i];
        write(pendingSamples[player], binaryFormat ? &pendingDirectBuffers[player] : nullptr);
        observedRow = observedRow || !pendingSamples[player].contains("light");
    }
    // Let the capture controller validate observed rows while the game runs on,
    // instead of only once the engine stops to ask it for a directive.
    if (scheduledQuietCapture && observedRow && !liveExport) {
        output.flush();
        if (!output) throw std::runtime_error("Cannot flush training export for the capture controller");
        std::cout << "GAIX {\"event\":\"rows\"}" << std::endl;
    }
    // Retain one record per player: command-only samples must not swap viewers
    // through the same scratch tree between regular cadence boundaries.
    pendingCount = 0;
    pendingBuildCommands.clear();
    pendingResolvedCommands.clear();
}

// Ask the controller which quiet frames need an observation only when the answer
// can matter. A directive stays valid until a command row or its last frame has
// passed: quiet rows it named cannot change it. Commands only move the schedule
// later, so nothing before the first frame of the latest answer can be selected.
// Every earlier row of this player is already written (flushSamples runs first
// each tick).
bool quietObservationWanted(int player, unsigned frame)
{
    if (liveExport) return false;  // the controller's only answer: no quiet frames
    QuietDirective &directive = quietDirectives[player];
    if (directive.current && !directive.frames.empty() && frame > directive.frames.back())
        directive.current = false;
    if (!directive.current) {
        if (frame < directive.earliest) return false;
        output.flush();
        if (!output) throw std::runtime_error("Cannot flush training export for the capture controller");
        std::cout << "GAIX " << Json({{"event", "capture"}, {"player", player}, {"frame", frame}}).dump() << std::endl;
        std::string line;
        if (!std::getline(std::cin, line)) throw std::runtime_error("Capture controller closed");
        const Json reply = Json::parse(line);
        if (!reply.is_object() || reply.at("player").get<int>() != player || reply.at("frame").get<unsigned>() != frame)
            throw std::runtime_error("Capture directive does not answer this request");
        directive.frames.clear();
        for (const Json &value : reply.at("frames")) {
            const unsigned wanted = value.get<unsigned>();
            if (wanted < frame) throw std::runtime_error("Capture directive names a past frame");
            directive.frames.push_back(wanted);
        }
        // No frames: the episode is finished, so no quiet row can be selected again.
        directive.earliest = directive.frames.empty() ? std::numeric_limits<unsigned>::max() : directive.frames.front();
        directive.current = true;
    }
    return std::find(directive.frames.begin(), directive.frames.end(), frame) != directive.frames.end();
}

Json position(const Coord3D *p, Json result = Json())
{
    if (!result.is_array()) result = reservedArray(3);
    auto &values = result.get_ref<Json::array_t &>();
    values.resize(3);
    values[0] = p->x; values[1] = p->y; values[2] = p->z;
    return result;
}

bool hasAttackMoveCommand(const CommandSet *set)
{
    if (set) for (int i = 0; i < MAX_COMMANDS_PER_SET; ++i) {
        const CommandButton *button = set->getCommandButton(i);
        if (button && button->getCommandType() == GUI_COMMAND_ATTACK_MOVE) return true;
    }
    return false;
}

bool retainedEntityTemplate(const ThingTemplate *t)
{
    // Classification uses static template flags, not hidden object state.
    // Foliage is cosmetic observation clutter, including optimized trees.
    if (t->isKindOf(KINDOF_SHRUBBERY) || t->isKindOf(KINDOF_OPTIMIZED_TREE)) return false;
    // Short-lived weapons/FX must never enter persistent unit sighting memory.
    if (t->isKindOf(KINDOF_PROJECTILE) || t->isKindOf(KINDOF_SMALL_MISSILE)
        || t->isKindOf(KINDOF_INERT) || t->isKindOf(KINDOF_CLEANUP_HAZARD)
        || t->isKindOf(KINDOF_HULK) || t->isKindOf(KINDOF_PARACHUTE)
        || t->isKindOf(KINDOF_DRAWABLE_ONLY) || t->isKindOf(KINDOF_WAVE_EFFECT)
        || t->isKindOf(KINDOF_WAVEGUIDE) || t->isKindOf(KINDOF_BLAST_CRATER)) return false;
    // Fire walls, dying-infantry effects, debris and invisible power markers
    // are unattackable objects. Keep unattackable structures/bridges: these
    // can still be persistent, meaningful map obstacles.
    return !t->isKindOf(KINDOF_UNATTACKABLE) || t->isKindOf(KINDOF_STRUCTURE)
        || t->isKindOf(KINDOF_BRIDGE);
}

bool retainedNeutralTemplate(const ThingTemplate *t)
{
    // Objects of non-playable sides are kept only for gameplay roles: economy,
    // capture, garrison/transport, repair, crates, hazards, crossings and armed
    // faction actors. Barrels, fences, walls, piers, ruins, animals, civilians and
    // civilian traffic are scenery clutter, like foliage. Static template data only.
    static const KindOfType roles[] = {KINDOF_SUPPLY_SOURCE, KINDOF_SUPPLY_SOURCE_ON_PREVIEW,
        KINDOF_TECH_BUILDING, KINDOF_CAPTURABLE, KINDOF_CASH_GENERATOR, KINDOF_REPAIR_PAD, KINDOF_HEAL_PAD,
        KINDOF_CRATE, KINDOF_MINE, KINDOF_BOOBY_TRAP, KINDOF_DEMOTRAP, KINDOF_BRIDGE, KINDOF_LANDMARK_BRIDGE,
        KINDOF_BRIDGE_TOWER, KINDOF_GARRISONABLE_UNTIL_DESTROYED};
    for (KindOfType role : roles)
        if (t->isKindOf(role)) return true;
    // Civilian cars, boats, aircraft and trains carry CAN_ATTACK (and cars a weapon
    // set) for ambient behaviour; only faction-side armed objects are actors.
    if (t->isKindOf(KINDOF_CAN_ATTACK) && t->getDefaultOwningSide() != "Civilian") return true;
    const ModuleInfo &modules = t->getBehaviorModuleInfo();
    for (int i = 0; i < modules.getCount(); ++i)
        if (std::strstr(modules.getNthName(i).str(), "Contain") || std::strstr(modules.getNthName(i).str(), "CrateCollide"))
            return true;
    return false;
}

// Templates are static during a game, and each sample scans every object at least twice.
struct RetainedTemplate { const ThingTemplate *type = nullptr; bool entity = false, neutral = false; int dock = -1;
    bool crateKnown = false; const CrateCollideModuleData *crate = nullptr; };
std::vector<RetainedTemplate> retainedTemplates = std::vector<RetainedTemplate>(4096);

bool retainedEntity(const Object *o)
{
    // Ownership is observable; playable sides keep every retained template.
    const Player *owner = o->getControllingPlayer();
    const ThingTemplate *type = o->getTemplate();
    RetainedTemplate &known = retainedTemplates[(reinterpret_cast<size_t>(type) >> 4) & 4095];
    if (known.type != type) {
        known.type = type;
        known.entity = retainedEntityTemplate(type);
        known.neutral = known.entity && retainedNeutralTemplate(type);
        known.dock = -1;
        known.crateKnown = false;
    }
    return known.entity && ((owner && owner->isPlayableSide()) || known.neutral);
}

// Crates on the ground (salvage, money, level-up, ...) have no body (InactiveBody), so the engine counts them dead
// from creation, yet they are drawn and collected (user, 21 Dec 2026: crates must be seen, salvage crates by GLA
// above all). The crate's collide data; null for anything else. Pickup crate modules sit only on crate objects
// (a hijacker's or saboteur's CrateCollide is on a living unit and is not one of these).
const CrateCollideModuleData *findPickupCrate(const ThingTemplate *type)
{
    static const char *const PICKUPS[] = {"SalvageCrateCollide", "MoneyCrateCollide", "VeterancyCrateCollide",
        "UnitCrateCollide", "HealCrateCollide", "ShroudCrateCollide"};
    const ModuleInfo &modules = type->getBehaviorModuleInfo();
    for (size_t i = 0; i < static_cast<size_t>(modules.getCount()); ++i)
        for (const char *name : PICKUPS)
            if (modules.getNthName(i).compare(name) == 0)
                return static_cast<const CrateCollideModuleData *>(modules.getNthData(i));
    return nullptr;
}
// Asked of every dead or crate-like object in every scan: remembered with the template's other static facts.
const CrateCollideModuleData *pickupCrate(const ThingTemplate *type)
{
    RetainedTemplate &known = retainedTemplates[(reinterpret_cast<size_t>(type) >> 4) & 4095];
    if (known.type != type) return findPickupCrate(type);
    if (!known.crateKnown) {
        known.crate = findPickupCrate(type);
        known.crateKnown = true;
    }
    return known.crate;
}

// Alive for the observation: not dead, or a crate lying on the ground.
bool observedAlive(const Object *o)
{
    return !o->isDestroyed() && (!o->isEffectivelyDead() || pickupCrate(o->getTemplate()));
}

// A crate is drawn only for players who could collect it: the salvage crate's W3DScienceModelDraw RequiredScience
// is its PickupScience (SCIENCE_GLA), so China and USA never see one; money and level-up crates have none.
bool crateDrawnFor(const Object *o, const Player *viewer)
{
    const CrateCollideModuleData *crate = pickupCrate(o->getTemplate());
    return !crate || crate->m_pickupScience == SCIENCE_INVALID || viewer->hasScience(crate->m_pickupScience);
}

// A GLA fake structure looks like the real one to its enemies (user, 21 Dec 2026): the real template, named as the
// fake without "Fake" (Demo_FakeGLABarracks -> Demo_GLABarracks). Its owner and allies know it is fake.
const ThingTemplate *apparentTemplate(const Object *o, const Player *viewer)
{
    const ThingTemplate *type = o->getTemplate();
    if (!type->isKindOf(KINDOF_FS_FAKE) || !viewer || viewer->getRelationship(o->getTeam()) != ENEMIES) return type;
    const std::string name = type->getName().str();
    const size_t at = name.find("Fake");
    const ThingTemplate *real = at == std::string::npos ? nullptr
        : TheThingFactory->findTemplate(AsciiString((name.substr(0, at)+name.substr(at+4)).c_str()));
    return real ? real : type;
}

// A template's starting maximum health (its body module's MaxHealth; every body but InactiveBody is an ActiveBody).
float templateMaxHealth(const ThingTemplate *type)
{
    const ModuleInfo &modules = type->getBehaviorModuleInfo();
    for (size_t i = 0; i < static_cast<size_t>(modules.getCount()); ++i) {
        const std::string name = modules.getNthName(i).str();
        if (name.size() > 4 && name.compare(name.size()-4, 4, "Body") == 0 && name != "InactiveBody")
            return static_cast<const ActiveBodyModuleData *>(modules.getNthData(i))->m_maxHealth;
    }
    return 0.0f;
}

// What an enemy sees of an apparent stand-in: the real template's name, and the fake's health-bar fraction of the
// real template's maximum. Health and maximum in, health and maximum out.
void apparentHealth(const ThingTemplate *shown, const Object *o, float &health, float &maximum)
{
    if (shown == o->getTemplate() || maximum <= 0) return;
    const float real = templateMaxHealth(shown);
    if (real <= 0) return;
    health = health/maximum*real;
    maximum = real;
}

// The unit's weapon-set art, which everyone who sees it sees (WeaponSet.h maps these flags to model conditions):
// GLA salvage, one or two crates collected (user, 21 Dec 2026: graphically communicated, must be known), and a
// player upgrade's visible weapon (a Humvee's TOW, ...).
int salvageLevel(const Object *o)
{
    return o->testWeaponSetFlag(WEAPONSET_CRATEUPGRADE_TWO) ? 2 : o->testWeaponSetFlag(WEAPONSET_CRATEUPGRADE_ONE) ? 1 : 0;
}

bool upgradeArt(const Object *o)
{
    return o->testWeaponSetFlag(WEAPONSET_PLAYER_UPGRADE);
}

// The construction percentage the client writes over a building it draws as a scaffold (Drawable::drawConstructPercent:
// under construction, not sold), whoever owns it; -1 where none is drawn. A fog ghost keeps its last sight of it.
float drawnConstruction(const Object *o)
{
    return o->testStatus(OBJECT_STATUS_UNDER_CONSTRUCTION) && !o->testStatus(OBJECT_STATUS_SOLD)
        ? o->getConstructionPercent() : -1.0f;
}

// What a vehicle visibly carries on top (user, 21 Dec 2026): 1 Gattling cannon, 2 propaganda tower, 3 battle bunker. The
// add-on is an object contained by its Overlord or Helix, so the rule that hides occupants hid every enemy's.
int drawnAddon(const Object *o)
{
    const ContainModuleInterface *contain = o->getContain();
    const Object *rider = contain ? contain->friend_getRider() : nullptr;
    if (!rider) return 0;
    const char *name = rider->getTemplate()->getName().str();
    // A Combat Bike's rider, drawn on it, decides its weapon (22 Dec 2026): 4 worker, 5 rebel, 6 RPG trooper, 7 Jarmen
    // Kell, 8 terrorist, 9 hijacker, 10 saboteur.
    if (contain->isRiderChangeContain()) {
        static const char *const RIDERS[] = {"Worker", "Rebel", "TunnelDefender", "JarmenKell", "Terrorist", "Hijacker", "Saboteur"};
        for (int i = 0; i < 7; ++i) if (strstr(name, RIDERS[i])) return 4 + i;
        return 0;
    }
    if (!rider->isKindOf(KINDOF_PORTABLE_STRUCTURE)) return 0;
    if (!strstr(name, "Overlord") && !strstr(name, "Helix")) return 0;
    return strstr(name, "GattlingCannon") ? 1 : strstr(name, "PropagandaTower") ? 2 : strstr(name, "BattleBunker") ? 3 : 0;
}

// The battle plan a Strategy Center has deployed, from the start of unpacking to the end of packing: 1 bombardment, 2 hold
// the line, 3 search and destroy. Public: BattlePlanUpdate messages and voices every new plan to all players (user, 21 Dec
// 2026), so the observation lists each player's, scouted or not.
int deployedBattlePlan(const Object *o)
{
    if (!o->isKindOf(KINDOF_FS_STRATEGY_CENTER) || o->isEffectivelyDead() || o->isDestroyed() || !o->getControllingPlayer()) return 0;
    static const NameKeyType key = NAMEKEY("BattlePlanUpdate");
    const BattlePlanUpdate *plan = static_cast<const BattlePlanUpdate *>(o->findUpdateModule(key));
    return plan ? static_cast<int>(plan->getDisplayedBattlePlan()) : 0;
}

// Combat bonuses the client draws on any seen unit, as bits: horde decal 1, with nationalism 2, with fanaticism 4
// (HordeUpdate); propaganda icon 8, subliminal 16 (Drawable::drawEnthusiastic); frenzy tint 32. Nationalism outlasts
// the horde in the logic but is drawn only within it.
int drawnMorale(const Object *o)
{
    int bits = 0;
    if (o->testWeaponBonusCondition(WEAPONBONUSCONDITION_HORDE)) {
        bits |= 1;
        if (o->testWeaponBonusCondition(WEAPONBONUSCONDITION_NATIONALISM)) {
            bits |= 2;
            if (o->testWeaponBonusCondition(WEAPONBONUSCONDITION_FANATICISM)) bits |= 4;
        }
    }
    if (o->testWeaponBonusCondition(WEAPONBONUSCONDITION_ENTHUSIASTIC)) {
        bits |= 8;
        if (o->testWeaponBonusCondition(WEAPONBONUSCONDITION_SUBLIMINAL)) bits |= 16;
    }
    if (o->testWeaponBonusCondition(WEAPONBONUSCONDITION_FRENZY_ONE) || o->testWeaponBonusCondition(WEAPONBONUSCONDITION_FRENZY_TWO)
        || o->testWeaponBonusCondition(WEAPONBONUSCONDITION_FRENZY_THREE)) bits |= 32;
    return bits;
}

// An object's modules come from its template, so one object answers for all.
bool hasDockInterface(Object *o)
{
    const ThingTemplate *type = o->getTemplate();
    RetainedTemplate &known = retainedTemplates[(reinterpret_cast<size_t>(type) >> 4) & 4095];
    if (known.type != type || known.dock < 0) {
        bool dock = false;
        for (BehaviorModule **module = o->getBehaviorModules(); *module; ++module)
            if ((*module)->getDockUpdateInterface()) { dock = true; break; }
        if (known.type != type) return dock;
        known.dock = dock;
    }
    return known.dock != 0;
}

bool persistentSightingTemplate(const ThingTemplate *t)
{
    // Re-export fix 5 (scripts/training_data_review.md): the observation holds only what the
    // player's screen shows. Hidden mobile units are not kept; the game draws fog ghosts only
    // for immobile objects (PartitionData attach: KINDOF_IMMOBILE), so those stay as sightings.
    if (!t->isKindOf(KINDOF_IMMOBILE)) return false;
    const ModuleInfo &modules = t->getBehaviorModuleInfo();
    for (int i = 0; i < modules.getCount(); ++i) {
        const AsciiString &name = modules.getNthName(i);
        // Delivery/strike aircraft and the circling gunship are useful while
        // visible, but their old positions do not belong in persistent memory.
        if (name == "DeliverPayloadAIUpdate" || name == "SpectreGunshipUpdate") return false;
        if (name == "LifetimeUpdate") {
            const auto *lifetime = static_cast<const LifetimeUpdateModuleData *>(modules.getNthData(i));
            if (lifetime->m_minFrames || lifetime->m_maxFrames) return false;
        }
    }
    return true;
}

// An immobile neutral object the viewer has never had in clear view but sees through the fog (user, 21 Dec 2026).
// Multiplayer starts with the whole map revealed (multiplayer.ini UseShroud = No), and the game then draws every such
// object in fog from the first frame (PartitionData::getShroudedStatus): supplies, tech and civilian buildings.
bool drawnInFog(const Object *o, const Player *viewer)
{
    return !o->getContainedBy() && !o->getStealth() && !o->testStatus(OBJECT_STATUS_STEALTHED)
        && viewer->getRelationship(o->getTeam()) == NEUTRAL
        && o->getShroudedStatus(viewer->getPlayerIndex()) == OBJECTSHROUD_FOGGED
        && persistentSightingTemplate(o->getTemplate());
}

// ---- Observation v11 (re-export batch, user 15 Nov 2026) ----------------------------------------
// Everything below is what a player perceives right now; none of it enters sighting memory.

// Transient battlefield effects: projectiles and missiles in flight, and ground hazards (fire
// fields and walls, toxin/anthrax, radiation). retainedEntityTemplate excludes all of these.
enum { EFFECT_NONE = 0, EFFECT_PROJECTILE = 1, EFFECT_HAZARD = 2 };
int effectTemplateKind(const ThingTemplate *t)
{
    if (t->isKindOf(KINDOF_PROJECTILE) || t->isKindOf(KINDOF_SMALL_MISSILE)) return EFFECT_PROJECTILE;
    if (t->isKindOf(KINDOF_CLEANUP_HAZARD)) return EFFECT_HAZARD;
    if (!t->isKindOf(KINDOF_UNATTACKABLE) || t->isKindOf(KINDOF_STRUCTURE) || t->isKindOf(KINDOF_BRIDGE)) return EFFECT_NONE;
    // Unattackable damage areas (Dragon fire walls, napalm, firestorms) burn through a FireWeaponUpdate.
    const ModuleInfo &modules = t->getBehaviorModuleInfo();
    for (int i = 0; i < modules.getCount(); ++i)
        if (modules.getNthName(i) == "FireWeaponUpdate") return EFFECT_HAZARD;
    return EFFECT_NONE;
}
std::vector<std::pair<const ThingTemplate *, int>> effectTemplates(4096, {nullptr, EFFECT_NONE});
int effectKind(const Object *o)
{
    const ThingTemplate *type = o->getTemplate();
    auto &known = effectTemplates[(reinterpret_cast<size_t>(type) >> 4) & 4095];
    if (known.first != type) known = {type, effectTemplateKind(type)};
    return known.second;
}
const char *effectName(int kind) { return kind == EFFECT_PROJECTILE ? "projectile" : "hazard"; }

// Ballistic shells move by position along a flight path (any physics they carry is not their motion).
Coord3D effectVelocity(const Object *o)
{
    static const NameKeyType key = NAMEKEY("DumbProjectileBehavior");
    if (const auto *shell = static_cast<const DumbProjectileBehavior *>(o->findUpdateModule(key)))
        return shell->getFlightVelocity();
    const PhysicsBehavior *physics = o->getPhysics();
    return physics ? *physics->getVelocity() : Coord3D{0, 0, 0};
}

// Muzzle flashes and tracers: a shot within the last half second, by the object or by an occupant
// firing out of it (garrisons, fire ports). Hidden occupants stay hidden; only the flash shows.
bool firingVisibly(const Object *o, unsigned frame, bool occupants = true)
{
    if (o->testStatus(OBJECT_STATUS_IS_FIRING_WEAPON)) return true;
    const unsigned window = LOGICFRAMES_PER_SECOND/2;
    for (int slot = PRIMARY_WEAPON; slot < WEAPONSLOT_COUNT; ++slot) {
        const Weapon *weapon = o->getWeaponInWeaponSlot(static_cast<WeaponSlotType>(slot));
        const UnsignedInt last = weapon ? weapon->getLastShotFrame() : 0;
        if (last && last <= frame && frame-last <= window) return true;
    }
    if (occupants)
        if (const ContainModuleInterface *contain = o->getContain())
            if (const ContainedItemsList *items = contain->getContainedItemsList())
                for (const Object *inside : *items)
                    if (firingVisibly(inside, frame, false)) return true;
    return false;
}
// The green poison tint and the flames on a burning unit.
bool poisonedVisibly(const Object *o)
{
    static const NameKeyType key = NAMEKEY("PoisonedBehavior");
    const auto *poison = static_cast<const PoisonedBehavior *>(o->findUpdateModule(key));
    return poison && poison->isPoisoned();
}
bool burningVisibly(const Object *o) { return o->testStatus(OBJECT_STATUS_AFLAME); }

// v13 (user, 4 Dec 2026): what the screen shows on a unit that the export dropped. Each copies a client draw
// condition, never the logic state behind it, and goes only on entities the viewer sees (false on fog ghosts).
struct VisibleStatus {
    bool disabledIcon = false, selling = false, abilityTargeted = false, stealthed = false, detected = false;
    unsigned abilityTarget = 0, firingAt = 0;
};
// Objects something is aiming a drawn ability at (SpecialAbilityUpdate::trainingTargetID), whoever owns either:
// the target flashes or the stream/laser lands on it even when the user is hidden. Sorted; refreshed per sample.
std::vector<unsigned> drawnAbilityTargets;
void refreshDrawnAbilityTargets()
{
    drawnAbilityTargets.clear();
    for (Object *o = TheGameLogic->getFirstObject(); o; o = o->getNextObject()) {
        if (!o->testStatus(OBJECT_STATUS_IS_USING_ABILITY) || o->isEffectivelyDead()) continue;
        for (BehaviorModule **module = o->getBehaviorModules(); *module; ++module) {
            SpecialPowerUpdateInterface *power = (*module)->getSpecialPowerUpdateInterface();
            if (!power || !power->isSpecialAbility()) continue;
            const ObjectID target = static_cast<SpecialAbilityUpdate *>(power)->trainingTargetID(TRUE);
            if (target != INVALID_ID) drawnAbilityTargets.push_back(static_cast<unsigned>(target));
        }
    }
    std::sort(drawnAbilityTargets.begin(), drawnAbilityTargets.end());
}
// The target of the object's special ability: an owner knows its own order's target from the start; anyone else
// sees it only while the game draws the link.
ObjectID abilityTargetOf(Object *o, bool own)
{
    for (BehaviorModule **module = o->getBehaviorModules(); *module; ++module) {
        SpecialPowerUpdateInterface *power = (*module)->getSpecialPowerUpdateInterface();
        if (!power || !power->isSpecialAbility()) continue;
        const ObjectID target = static_cast<SpecialAbilityUpdate *>(power)->trainingTargetID(own ? FALSE : TRUE);
        if (target != INVALID_ID) return target;
    }
    return INVALID_ID;
}
// Whom a unit is shooting at while it visibly fires: the shot (tracer, beam, projectile) runs from it to the
// victim. A garrison's is its firing occupant's. The Avenger's designator paint shows only as this beam.
ObjectID firingAtOf(Object *o, unsigned frame, bool occupants = true)
{
    if (firingVisibly(o, frame, false))
        if (AIUpdateInterface *ai = o->getAIUpdateInterface())
            if (ai->getCurrentVictimID() != INVALID_ID) return ai->getCurrentVictimID();
    if (occupants)
        if (ContainModuleInterface *contain = o->getContain())
            if (const ContainedItemsList *items = contain->getContainedItemsList())
                for (Object *inside : *items) {
                    const ObjectID victim = firingAtOf(inside, frame, false);
                    if (victim != INVALID_ID) return victim;
                }
    return INVALID_ID;
}
// A link is exported only to an entity the viewer has: its own or one it sees now.
unsigned seenTarget(ObjectID id, Player *viewer)
{
    if (id == INVALID_ID) return 0;
    Object *target = TheGameLogic->findObjectByID(id);
    if (!target || target->isEffectivelyDead() || target->isDestroyed() || !retainedEntity(target)) return 0;
    if (target->getControllingPlayer() != viewer && !TrainingObjectVisibleTo(target, viewer->getPlayerIndex())) return 0;
    return static_cast<unsigned>(id);
}
VisibleStatus visibleStatus(Object *o, Player *viewer, unsigned frame)
{
    VisibleStatus result;
    const bool own = o->getControllingPlayer() == viewer;
    // Drawable::drawDisabled: one lightning icon, the same for each of these (the type is not shown).
    result.disabledIcon = o->isDisabledByType(DISABLED_HACKED) || o->isDisabledByType(DISABLED_PARALYZED)
        || o->isDisabledByType(DISABLED_EMP) || o->isDisabledByType(DISABLED_SUBDUED)
        || o->isDisabledByType(DISABLED_UNDERPOWERED);
    // A sold building's scaffold comes down (BuildAssistant::sellObject).
    result.selling = o->testStatus(OBJECT_STATUS_SOLD);
    result.abilityTargeted = std::binary_search(drawnAbilityTargets.begin(), drawnAbilityTargets.end(),
                                                static_cast<unsigned>(o->getID()));
    // Stealth as drawn for the viewer: its own stealthed units see-through, a detected one with the overlay.
    if (StealthUpdate *stealth = o->getStealth()) {
        const StealthLookType look = stealth->getStealthLookForPlayer(viewer);
        result.detected = look == STEALTHLOOK_VISIBLE_DETECTED || look == STEALTHLOOK_VISIBLE_FRIENDLY_DETECTED;
        result.stealthed = result.detected || look == STEALTHLOOK_VISIBLE_FRIENDLY;
    }
    result.abilityTarget = seenTarget(abilityTargetOf(o, own), viewer);
    // Own units already carry their victim (task combat_target).
    if (!own) result.firingAt = seenTarget(firingAtOf(o, frame), viewer);
    return result;
}
void setVisibleStatus(Json &j, const VisibleStatus &status)
{
    j["disabled_icon"] = status.disabledIcon; j["selling"] = status.selling;
    j["ability_targeted"] = status.abilityTargeted; j["stealthed"] = status.stealthed; j["detected"] = status.detected;
    j["ability_target"] = status.abilityTarget; j["firing_at"] = status.firingAt;
}

// Public superweapon countdowns: exactly the timers InGameUI draws for every player (its own list,
// so powers hidden by script or by an unearned science are left out), with the display's rules.
template<class Visit> void publicSuperweapons(Visit visit)
{
    if (!TheInGameUI) return;
    const UnsignedInt now = TheGameLogic->getFrame();
    TheInGameUI->forEachDisplayedSuperweapon([&](Int playerIndex, const SuperweaponInfo &info) {
        Object *owner = TheGameLogic->findObjectByID(info.m_id);
        const Player *player = ThePlayerList->getNthPlayer(playerIndex);
        if (!owner || !player || owner->testStatus(OBJECT_STATUS_UNDER_CONSTRUCTION)) return;
        SpecialPowerModuleInterface *power = owner->getSpecialPowerModule(info.getSpecialPowerTemplate());
        if (!power) return;
        const UnsignedInt ready = power->getReadyFrame();
        visit(player, info.getSpecialPowerTemplate()->getName().str(),
              ready > now ? static_cast<int>((ready-now)/LOGICFRAMES_PER_SECOND) : 0, static_cast<bool>(power->isReady()));
    });
}

// Special-power launch sounds (SpecialPowerModule::aboutToDoSpecialPower): the sound at the
// launcher, the sound at the target, and EVA's superweapon announcement. Each is heard by the
// audience its AudioEventInfo names (AudioManager::shouldPlayLocally), evaluated per player. A cue
// lasts CUE_SECONDS; its position is given only where the listener has vision (sound is heard near
// the camera, so a far-off launch carries no location).
struct PowerCue {
    unsigned frame = 0;
    int owner = -1;
    std::string power;
    bool hasTarget = false, announced = false;
    Coord3D source{}, target{};
    unsigned sourceAudience = 0, targetAudience = 0;
};
std::vector<PowerCue> powerCues;
const unsigned CUE_SECONDS = 10;  // User review, 26 Nov 2026 (was 5).
unsigned soundAudience(const AudioEventRTS *sound)
{
    if (!sound || sound->getEventName().isEmpty() || !TheAudio) return 0;
    const AudioEventInfo *info = TheAudio->findAudioEventInfo(sound->getEventName());
    if (!info) return 0;
    // shouldPlayLocally treats a sound with no audience restriction as heard by everyone.
    return BitIsSet(info->m_type, (ST_PLAYER | ST_ALLIES | ST_ENEMIES | ST_EVERYONE)) ? info->m_type : ST_EVERYONE;
}
bool hears(unsigned audience, int ownerIndex, const Player *listener)
{
    const Player *owner = ThePlayerList->getNthPlayer(ownerIndex);
    if (!audience || !owner || !listener || !listener->getDefaultTeam()) return false;
    if (BitIsSet(audience, ST_EVERYONE)) return true;
    if (BitIsSet(audience, ST_PLAYER)) return owner == listener;
    if (BitIsSet(audience, ST_ALLIES)) return owner != listener && owner->getRelationship(listener->getDefaultTeam()) == ALLIES;
    if (BitIsSet(audience, ST_ENEMIES)) return owner->getRelationship(listener->getDefaultTeam()) == ENEMIES;
    return false;
}
template<class Visit> void audibleCues(Player *listener, unsigned frame, Visit visit)
{
    const int index = static_cast<int>(listener->getPlayerIndex());
    auto seen = [index](const Coord3D &where) {
        return ThePartitionManager->getShroudStatusForPlayer(index, &where) == CELLSHROUD_CLEAR;
    };
    for (const PowerCue &cue : powerCues) {
        if (cue.frame > frame || frame-cue.frame > CUE_SECONDS*LOGICFRAMES_PER_SECOND) continue;
        const bool atSource = hears(cue.sourceAudience, cue.owner, listener);
        const bool atTarget = cue.hasTarget && hears(cue.targetAudience, cue.owner, listener);
        if (!atSource && !atTarget && !cue.announced) continue;
        const Coord3D *where = atTarget && seen(cue.target) ? &cue.target : atSource && seen(cue.source) ? &cue.source : nullptr;
        visit(cue, frame-cue.frame, where);
    }
}

Json taskReference(ObjectID id, Player *owner, Json result = Json())
{
    if (id == INVALID_ID) return taskStatus("none", std::move(result));
    Object *target = TheGameLogic->findObjectByID(id);
    // Missing, dead and hidden objects share one response. Never refresh a
    // hidden target's attributes through the owner's internal AI pointer.
    if (target && !target->isEffectivelyDead() && retainedEntity(target)
        && (target->getControllingPlayer() == owner || TrainingObjectVisibleTo(target, owner->getPlayerIndex())))
    {
        if (!result.is_object()) result = reservedObject(2);
        setString(result["status"], "current");
        result["id"] = static_cast<unsigned>(id);
        return result;
    }
    return taskStatus("unavailable", std::move(result));
}

// Using a special ability now (Red Guard capture, Dragon firewall, Black Lotus, a hacker at work): unit task 'ability'
// (feature review, 26 Nov 2026).
bool usingAbility(Object *object, AIUpdateInterface *ai)
{
    for (BehaviorModule **module = object->getBehaviorModules(); *module; ++module) {
        SpecialPowerUpdateInterface *power = (*module)->getSpecialPowerUpdateInterface();
        if (power && power->isSpecialAbility() && power->isActive()) return true;
    }
    HackInternetAIInterface *hack = ai ? ai->getHackInternetAIInterface() : nullptr;
    return hack && (hack->isHacking() || hack->isHackingPackingOrUnpacking());
}

Json unitTask(Object *object, Json j = Json())
{
    ExportTimer timer(EXPORT_TASK);
    AIUpdateInterface *ai = object->getAIUpdateInterface();
    Player *owner = object->getControllingPlayer();
    ExportTimer defaults(EXPORT_TASK_DEFAULTS);
    if (!j.is_object()) j = reservedObject(12);
    setString(j["kind"], "unknown");
    j["available"] = true;
    j["moving"] = false;
    j["attacking"] = false;
    j["waiting_for_path"] = false;
    j["busy"] = false;
    j["disabled"] = static_cast<bool>(object->isDisabled());
    Json previousDestination = std::move(j["destination"]);
    j["destination"] = nullptr;
    j["target"] = taskStatus("none", std::move(j["target"]));
    j["combat_target"] = taskStatus("none", std::move(j["combat_target"]));
    Json cargo = std::move(j["cargo"]);
    if (!cargo.is_object()) cargo = reservedObject(4);
    cargo.erase("boxes"); cargo.erase("capacity"); cargo.erase("ferrying");
    cargo["available"] = false;
    j["cargo"] = std::move(cargo);
    j["preferred_dock"] = taskStatus("none", std::move(j["preferred_dock"]));
    defaults.stop();
    if (ai) {
        const AIStateType state = ai->getAIStateType();
        bool point = false, path = false, targetTask = false;
        switch (state) {
        case AI_IDLE: setString(j["kind"], "idle"); break;
        case AI_MOVE_TO: case AI_MOVE_AND_TIGHTEN: setString(j["kind"], "move"); point = true; targetTask = true; break;
        case AI_FOLLOW_PATH: setString(j["kind"], "move"); path = true; break;
        case AI_FOLLOW_EXITPRODUCTION_PATH:
        case AI_FOLLOW_WAYPOINT_PATH_AS_TEAM: case AI_FOLLOW_WAYPOINT_PATH_AS_INDIVIDUALS:
        case AI_FOLLOW_WAYPOINT_PATH_AS_TEAM_EXACT: case AI_FOLLOW_WAYPOINT_PATH_AS_INDIVIDUALS_EXACT:
            setString(j["kind"], "move"); break;
        case AI_ATTACK_MOVE_TO: setString(j["kind"], "attack_move"); point = true; break;
        case AI_ATTACKFOLLOW_WAYPOINT_PATH_AS_INDIVIDUALS: case AI_ATTACKFOLLOW_WAYPOINT_PATH_AS_TEAM:
            setString(j["kind"], "attack_move"); break;
        case AI_ATTACK_OBJECT: case AI_FORCE_ATTACK_OBJECT: case AI_ATTACK_AND_FOLLOW_OBJECT:
            setString(j["kind"], "attack"); targetTask = true; break;
        case AI_ATTACK_POSITION: setString(j["kind"], "attack"); point = true; break;
        case AI_DOCK: setString(j["kind"], "dock"); targetTask = true; break;
        case AI_GUARD: case AI_GUARD_TUNNEL_NETWORK: case AI_GUARD_RETALIATE: setString(j["kind"], "guard"); break;
        // Boarding a transport or garrison, and leaving it: the container is the target (user, 2 Dec 2026).
        case AI_ENTER: setString(j["kind"], "enter"); targetTask = true; break;
        case AI_EXIT: case AI_EXIT_INSTANTLY: setString(j["kind"], "exit"); targetTask = true; break;
        case AI_MOVE_AND_EVACUATE: case AI_MOVE_AND_EVACUATE_AND_EXIT: setString(j["kind"], "evacuate"); point = true; break;
        default: setString(j["kind"], "other"); break;
        }
        // Kinds the state type does not tell (trainingTaskKind): a phase only refines idle/other, the rest replace.
        if (const char *special = ai->trainingTaskKind()) {
            if (!(!strcmp(special, "landing") || !strcmp(special, "landed") || !strcmp(special, "take_off") || !strcmp(special, "deployed"))) {
                setString(j["kind"], special);
                if (!strcmp(special, "evacuate")) point = true;
            } else if (j["kind"] == "idle" || j["kind"] == "other") setString(j["kind"], special);
        }
        if (usingAbility(object, ai)) setString(j["kind"], "ability");
        ObjectID goal = targetTask ? ai->getGoalObjectID() : INVALID_ID;
        DozerAIInterface *dozer = ai->getDozerAIInterface();
        if (dozer && dozer->getCurrentTask() != DOZER_TASK_INVALID) {
            const DozerTask task = dozer->getCurrentTask();
            setString(j["kind"], task == DOZER_TASK_BUILD ? "construct" : task == DOZER_TASK_REPAIR ? "repair" : "other");
            goal = dozer->getTaskTarget(task);
            point = path = false;
        }
        j["target"] = taskReference(goal, owner, std::move(j["target"]));
        if (goal != INVALID_ID) {
            if (j["target"]["status"] == "current")
                j["destination"] = position(TheGameLogic->findObjectByID(goal)->getPosition(), std::move(previousDestination));
        } else if (point) {
            j["destination"] = position(ai->getGoalPosition(), std::move(previousDestination));
        } else if (path && ai->getGoalPathEnd()) {
            j["destination"] = position(ai->getGoalPathEnd(), std::move(previousDestination));
        }
        j["moving"] = static_cast<bool>(ai->isMoving());
        j["attacking"] = static_cast<bool>(ai->isAttacking() || object->testStatus(OBJECT_STATUS_IS_ATTACKING));
        j["waiting_for_path"] = static_cast<bool>(ai->isWaitingForPath());
        j["busy"] = static_cast<bool>(ai->isBusy());
        j["combat_target"] = taskReference(ai->getCurrentVictimID(), owner, std::move(j["combat_target"]));
        SupplyTruckAIInterface *supply = ai->getSupplyTruckAIInterface();
        if (supply) {
            const bool ferrying = supply->isCurrentlyFerryingSupplies();
            const int boxes = supply->getNumberBoxes();
            Json cargo = std::move(j["cargo"]);
            cargo["available"] = true;
            cargo["boxes"] = boxes;
            cargo["capacity"] = supply->getMaxBoxes();
            cargo["ferrying"] = ferrying;
            j["cargo"] = std::move(cargo);
            j["preferred_dock"] = taskReference(supply->getPreferredDockID(), owner, std::move(j["preferred_dock"]));
            // The supply state machine delivers whenever it carries any boxes.
            if (ferrying) setString(j["kind"], boxes > 0 ? "return_supplies" : "collect");
        }
    } else setString(j["kind"], "idle");
    ProductionUpdateInterface *production = object->getProductionUpdateInterface();
    if (object->getConstructionPercent() != -1) setString(j["kind"], "construct");
    else if (production && production->firstProduction() && j["kind"] == "idle") setString(j["kind"], "produce");
    return j;
}

Json commandContext(const std::array<Json, MAX_PLAYER_COUNT> &records, Player *owner, unsigned frame, Json j = Json())
{
    const Json &record = records.at(owner->getPlayerIndex());
    if (record.is_null()) {
        if (!j.is_object() || j.size() != 1 || !j.contains("available")) j = reservedObject(1);
        j["available"] = false;
        return j;
    }
    if (j.is_object()) j.erase("age_seconds");
    reuseJson(j, record);
    j["age_seconds"] = static_cast<double>(frame-j["frame"].get<unsigned>()) / static_cast<int>(LOGICFRAMES_PER_SECOND);
    if (j.contains("target") && j["target"].contains("id")) {
        const ObjectID id = static_cast<ObjectID>(j["target"]["id"].get<unsigned>());
        j["target"] = taskReference(id, owner, std::move(j["target"]));
    }
    return j;
}

struct ObservationLookups {
    std::vector<std::pair<const AsciiString *, const CommandSet *>> commandSets;
    // Docks that pass TrainingCanDock's target test (alive, owned or visible).
    std::vector<Object *> docks;
    // Owned and currently visible objects: the only legal command targets.
    training_commands::Candidates commandTargets;
    training_commands::ObjectCommands commands;
    training_commands::PlayerCommands player;
};
// Reuse storage, but never retain lookup results across snapshots/game ticks.
ObservationLookups observationLookups;

const CommandSet *commandSetFor(Object *object, ObservationLookups &lookups)
{
    const AsciiString &name = object->getCommandSetString();
    for (const auto &entry : lookups.commandSets)
        if (*entry.first == name) return entry.second;
    ExportTimer timer(EXPORT_COMMAND_SET);
    const CommandSet *set = TheControlBar->findCommandSet(name);
    lookups.commandSets.emplace_back(&name, set);
    return set;
}

// World units per logic frame; objects without physics do not move this way.
Coord3D objectVelocity(const Object *object)
{
    const PhysicsBehavior *physics = object->getPhysics();
    return physics ? *physics->getVelocity() : Coord3D{0, 0, 0};
}

// Boxes left in a supply dock, pile or warehouse; 0 for every other object.
// Seen depletion is public: a sighting keeps the count from its last view.
int supplyBoxes(const Object *object)
{
    if (!object->isKindOf(KINDOF_SUPPLY_SOURCE)) return 0;
    static const NameKeyType key = NAMEKEY("SupplyWarehouseDockUpdate");
    const auto *warehouse = static_cast<const SupplyWarehouseDockUpdate *>(object->findUpdateModule(key));
    return warehouse ? warehouse->getBoxesStored() : 0;
}

// Frames until the current weapon can fire again; 0 when ready or unarmed.
unsigned weaponCooldownTicks(const Object *object, unsigned frame)
{
    const Weapon *weapon = object->getCurrentWeapon();
    const UnsignedInt next = weapon ? weapon->getPossibleNextShotFrame() : 0;
    return next > frame ? next-frame : 0;
}

// The current weapon's clip size (0: no clip) and shots left in it (observation v12). A MiG out of rockets must
// return to its airfield to rearm, and its cooldown alone reads as ready (user, 2 Dec 2026).
int clipSize(const Object *object)
{
    const Weapon *weapon = object->getCurrentWeapon();
    return weapon && weapon->getClipSize() > 0 ? weapon->getClipSize() : 0;
}

int clipAmmo(const Object *object)
{
    return clipSize(object) ? static_cast<int>(object->getCurrentWeapon()->getRemainingAmmo()) : 0;
}

// Frames since this object last took damage; -1 if it never has.
int ticksSinceDamage(const BodyModuleInterface *body, unsigned frame)
{
    const UnsignedInt last = body ? body->getLastDamageTimestamp() : 0;
    return last == 0 || last == 0xffffffff || last > frame ? -1 : static_cast<int>(frame-last);
}

// Weapon and armour identity (re-export fix 4, scripts/training_data_review.md). Templates get a
// per-game numeric id on first sight; each player's stream receives a template's stats once, in
// the observation where it first appears, before training gathers them by id. Stats are read
// without logic random numbers (never WeaponTemplate::getDelayBetweenShots).
struct TemplateCatalog {
    std::vector<const WeaponTemplate *> weapons;
    std::vector<const ArmorTemplate *> armors;
    std::array<size_t, MAX_PLAYER_COUNT> weaponsSent{}, armorsSent{};
    void reset() { weapons.clear(); armors.clear(); weaponsSent.fill(0); armorsSent.fill(0); }
    template<class T> static int id(std::vector<const T *> &list, const T *item)
    {
        if (!item) return -1;
        const auto found = std::find(list.begin(), list.end(), item);
        if (found != list.end()) return static_cast<int>(found-list.begin());
        list.push_back(item);
        return static_cast<int>(list.size()-1);
    }
} armsCatalog;

// An owned unit's current weapons, armour and fire bonus; any other unit its type's default
// weapon and armour sets with no bonus (its upgrades are not observable; veterancy is exported).
struct EntityArms {
    std::array<int, WEAPONSLOT_COUNT> weapons;
    int armor = -1;
    float damage = 1, range = 1, rate = 1;
};

EntityArms entityArms(const Object *object, bool own)
{
    EntityArms arms;
    arms.weapons.fill(-1);
    const ThingTemplate *type = object->getTemplate();
    if (own) {
        for (int slot = 0; slot < WEAPONSLOT_COUNT; ++slot) {
            const Weapon *weapon = object->getWeaponInWeaponSlot(static_cast<WeaponSlotType>(slot));
            arms.weapons[slot] = TemplateCatalog::id(armsCatalog.weapons, weapon ? weapon->getTemplate() : nullptr);
        }
        if (const Weapon *weapon = object->getCurrentWeapon()) {
            WeaponBonus bonus;
            weapon->computeTrainingBonus(object, bonus);
            arms.damage = bonus.getField(WeaponBonus::DAMAGE);
            arms.range = bonus.getField(WeaponBonus::RANGE);
            arms.rate = bonus.getField(WeaponBonus::RATE_OF_FIRE);
        }
        ArmorSetFlags flags;
        if (BodyModuleInterface *body = object->getBodyModule())
            for (int set = 0; set < ARMORSET_COUNT; ++set)
                if (body->testArmorSetFlag(static_cast<ArmorSetType>(set))) flags.set(static_cast<ArmorSetType>(set), 1);
        const ArmorTemplateSet *armor = type->findArmorTemplateSet(flags);
        arms.armor = TemplateCatalog::id(armsCatalog.armors, armor ? armor->getArmorTemplate() : nullptr);
    } else {
        const WeaponTemplateSet *set = type->findWeaponTemplateSet(WeaponSetFlags());
        for (int slot = 0; slot < WEAPONSLOT_COUNT; ++slot)
            arms.weapons[slot] = TemplateCatalog::id(armsCatalog.weapons, set ? set->getNth(static_cast<WeaponSlotType>(slot)) : nullptr);
        const ArmorTemplateSet *armor = type->findArmorTemplateSet(ArmorSetFlags());
        arms.armor = TemplateCatalog::id(armsCatalog.armors, armor ? armor->getArmorTemplate() : nullptr);
    }
    return arms;
}

// Stats of the templates this player's stream has not received yet; the shard keeps one table per game.
Json templateStats(int player)
{
    Json result = {{"weapons", Json::array()}, {"armors", Json::array()}};
    auto &catalog = armsCatalog;
    const WeaponBonus none;
    for (size_t i = catalog.weaponsSent[player]; i < catalog.weapons.size(); ++i) {
        const WeaponTemplate *t = catalog.weapons[i];
        result["weapons"].push_back({{"id", i}, {"name", t->getName().str()},
            {"range", t->getAttackRange(none)}, {"min_range", t->getMinimumAttackRange()},
            {"damage", t->getPrimaryDamage(none)}, {"radius", t->getPrimaryDamageRadius(none)},
            {"min_delay_frames", t->getMinDelayBetweenShots()}, {"max_delay_frames", t->getMaxDelayBetweenShots()},
            {"clip_size", t->getClipSize()}, {"clip_reload_frames", t->getClipReloadTime(none)},
            {"anti_mask", t->getAntiMask()}, {"damage_type", static_cast<int>(t->getDamageType())}});
    }
    catalog.weaponsSent[player] = catalog.weapons.size();
    for (size_t i = catalog.armorsSent[player]; i < catalog.armors.size(); ++i) {
        Json multipliers = Json::array();
        for (int damage = 0; damage < DAMAGE_NUM_TYPES; ++damage)
            multipliers.push_back(catalog.armors[i]->adjustDamage(static_cast<DamageType>(damage), 1.0f));
        result["armors"].push_back({{"id", i}, {"damage_multipliers", std::move(multipliers)}});
    }
    catalog.armorsSent[player] = catalog.armors.size();
    return result;
}

// Whether this structure can be captured: by the viewer, for anything not the viewer's; by an enemy, for the viewer's
// own. The target-side half of ActionManager::canCaptureBuilding (the capturer's power and readiness are its own
// inputs): a live, finished structure that is not immune, not garrisoned by visible units, and either an enemy's or
// marked CAPTURABLE (tech buildings) and not allied. Feature review, 26 Nov 2026.
bool capturableBy(const Object *object, const Player *viewer)
{
    if (!object->isKindOf(KINDOF_STRUCTURE) || object->isKindOf(KINDOF_IMMUNE_TO_CAPTURE) || object->isEffectivelyDead())
        return false;
    if (object->testStatus(OBJECT_STATUS_UNDER_CONSTRUCTION) || object->testStatus(OBJECT_STATUS_SOLD)) return false;
    if (const ContainModuleInterface *contain = object->getContain())
        if (contain->isGarrisonable() && contain->getContainCount() > contain->getStealthUnitsContained()) return false;
    const Player *owner = object->getControllingPlayer();
    if (owner == viewer) return true;
    const Relationship relation = viewer->getRelationship(object->getTeam());
    return relation == ENEMIES || (object->isKindOf(KINDOF_CAPTURABLE) && relation != ALLIES);
}

Json entity(Object *object, bool own, unsigned frame, ObservationLookups &lookups, Json j = Json())
{
    ExportTimer timer(EXPORT_ENTITY);
    Player *owner = object->getControllingPlayer();
    BodyModuleInterface *body = object->getBodyModule();
    ExportTimer base(EXPORT_ENTITY_BASE);
    if (!j.is_object() || j.value("own", !own) != own) j = reservedObject(own ? 42 : 16);
    j["id"] = static_cast<unsigned>(object->getID());
    setString(j["type"], object->getTemplate()->getName().str());
    j["owner"] = owner ? static_cast<int>(owner->getPlayerIndex()) : -1;
    j["position"] = position(object->getPosition(), std::move(j["position"]));
    j["health"] = body ? body->getHealth() : 0.0f;
    j["max_health"] = body ? body->getMaxHealth() : 0.0f;
    j["last_seen_frame"] = frame;
    j["visible"] = true;
    j["own"] = own;
    const Coord3D velocity = objectVelocity(object);
    j["velocity_x"] = velocity.x;
    j["velocity_y"] = velocity.y;
    j["facing"] = object->getOrientation();
    j["veterancy"] = static_cast<int>(object->getVeterancyLevel());
    j["salvage_level"] = salvageLevel(object);
    j["upgrade_art"] = upgradeArt(object);
    j["drawn_construction"] = drawnConstruction(object);
    j["addon"] = drawnAddon(object);
    j["morale"] = drawnMorale(object);
    j["supply_boxes"] = supplyBoxes(object);
    const EntityArms arms = entityArms(object, own);
    j["weapons"] = Json::array();
    for (const int id : arms.weapons) j["weapons"].push_back(id);
    j["armor"] = arms.armor;
    // v11: what a player sees on any visible unit right now (cleared on fog ghosts).
    j["firing"] = firingVisibly(object, frame);
    j["poisoned"] = poisonedVisibly(object);
    j["burning"] = burningVisibly(object);
    if (own) j["weapon_bonus"] = {arms.damage, arms.range, arms.rate};
    base.stop();
    if (own) {
        // No game tick or INI override occurs during this read-only snapshot.
        // Resolve each current command-set name once, then discard the cache.
        const CommandSet *set = commandSetFor(object, lookups);
        j["task"] = unitTask(object, std::move(j["task"]));
        ExportTimer capabilities(EXPORT_CAPABILITIES);
        j["radius"] = object->getGeometryInfo().getBoundingCircleRadius();
        // Current capabilities belong only to the owner. In particular,
        // garrisons and disabled/deploying weapons need more than a type name.
        j["has_weapon"] = static_cast<bool>(object->hasAnyWeapon());
        j["weapon_cooldown_ticks"] = weaponCooldownTicks(object, frame);
        j["ammo"] = clipAmmo(object);
        j["clip_size"] = clipSize(object);
        j["ticks_since_damage"] = ticksSinceDamage(body, frame);
        j["can_attack"] = static_cast<bool>(TrainingCanAttack(object));
        j["has_atk_move_cmd"] = hasAttackMoveCommand(set);
        j["can_attack_move"] = j["can_attack"].get<bool>() && j["has_atk_move_cmd"].get<bool>()
            && !object->isKindOf(KINDOF_IMMOBILE) && object->getAIUpdateInterface();
        capabilities.stop();
        // Exact owner command legality, limited to owned/currently visible
        // destinations. Never probe remembered hidden entities for this mask.
        if (!j["dock_targets"].is_array()) j["dock_targets"] = Json::array();
        j["dock_targets"].clear();
        if (object->getAIUpdateInterface()) {
            ExportTimer timer(EXPORT_DOCK);
            for (Object *target : lookups.docks)
                if (TrainingCanDock(object, target))
                    j["dock_targets"].push_back(static_cast<unsigned>(target->getID()));
        }
        if (!j["resume_targets"].is_array()) j["resume_targets"] = Json::array();
        j["resume_targets"].clear();
        if (object->getAIUpdateInterface() && object->getAIUpdateInterface()->getDozerAIInterface()) {
            ExportTimer timer(EXPORT_RESUME);
            for (Object *target = TheGameLogic->getFirstObject(); target; target = target->getNextObject())
                if (TrainingCanResumeConstruction(object, target))
                    j["resume_targets"].push_back(static_cast<unsigned>(target->getID()));
        }
        ExportTimer links(EXPORT_ENTITY_LINKS);
        Object *producer = TheGameLogic->findObjectByID(object->getProducerID());
        Object *builder = TheGameLogic->findObjectByID(object->getBuilderID());
        if (producer && producer->getControllingPlayer() == owner)
            j["producer_id"] = static_cast<unsigned>(producer->getID());
        else j.erase("producer_id");
        if (builder && builder->getControllingPlayer() == owner)
            j["builder_id"] = static_cast<unsigned>(builder->getID());
        else j.erase("builder_id");
        j["construction_percent"] = object->getConstructionPercent();
        setString(j["ai_state"], object->getAIUpdateInterface()
            ? object->getAIUpdateInterface()->getCurrentStateName().str() : "");
        links.stop();
        ExportTimer queue(EXPORT_PRODUCTION);
        if (!j["production_queue"].is_array()) j["production_queue"] = Json::array();
        size_t produced = 0;
        ProductionUpdateInterface *production = object->getProductionUpdateInterface();
        if (production) {
            for (const ProductionEntry *p = production->firstProduction(); p; p = production->nextProduction(p)) {
                Json &entry = arraySlot(j["production_queue"], produced++);
                if (!entry.is_object()) entry = reservedObject(6);
                entry["production_id"] = static_cast<unsigned>(p->getProductionID());
                entry["kind"] = static_cast<int>(p->getProductionType());
                entry["progress"] = p->getPercentComplete();
                entry["remaining_quantity"] = p->getProductionQuantityRemaining();
                // Unit and upgrade pointers share a union: only the type discriminates.
                const bool unit = p->getProductionType() == PRODUCTION_UNIT && p->getProductionObject();
                const bool upgrade = p->getProductionType() == PRODUCTION_UPGRADE && p->getProductionUpgrade();
                if (unit) setString(entry["unit_type"], p->getProductionObject()->getName().str());
                else entry.erase("unit_type");
                if (upgrade) setString(entry["upgrade"], p->getProductionUpgrade()->getUpgradeName().str());
                else entry.erase("upgrade");
            }
        }
        j["production_queue"].get_ref<Json::array_t &>().resize(produced);
        queue.stop();
        // These are the owner's current UI capabilities, never enemy state.
        ExportTimer menus(EXPORT_MENUS);
        if (!j["buildable_templates"].is_array()) j["buildable_templates"] = Json::array();
        if (!j["trainable_templates"].is_array()) j["trainable_templates"] = Json::array();
        size_t buildable = 0, trainable = 0;
        if (set) for (int i = 0; i < MAX_COMMANDS_PER_SET; ++i) {
            const CommandButton *button = set->getCommandButton(i);
            if (!button || !button->getThingTemplate()) continue;
            const ThingTemplate *what = button->getThingTemplate();
            if (button->getCommandType() == GUI_COMMAND_DOZER_CONSTRUCT
                && TheBuildAssistant->canMakeUnit(object, what) == CANMAKE_OK)
                setString(arraySlot(j["buildable_templates"], buildable++), what->getName().str());
            if (button->getCommandType() == GUI_COMMAND_UNIT_BUILD && production
                && TheBuildAssistant->canMakeUnit(object, what) == CANMAKE_OK
                && production->canQueueCreateUnit(what) == CANMAKE_OK)
                setString(arraySlot(j["trainable_templates"], trainable++), what->getName().str());
        }
        j["buildable_templates"].get_ref<Json::array_t &>().resize(buildable);
        j["trainable_templates"].get_ref<Json::array_t &>().resize(trainable);
        menus.stop();
        ExportTimer commandTimer(EXPORT_COMMANDS);
        auto &state = lookups.commands;
        training_commands::objectCommands(object, set, lookups.commandTargets, state);
        j["commands"] = Json::array();
        for (const char *name : state.available) j["commands"].push_back(name);
        j["command_cooldowns"] = Json::array();
        for (const auto &item : state.charging)
            j["command_cooldowns"].push_back({{"command", item.first}, {"ready_percent", item.second}});
        j["command_targets"] = Json::array();
        for (const auto &item : state.targets) j["command_targets"].push_back({{"command", item.first}, {"targets", item.second}});
        j["enter_targets"] = state.enterTargets;
        j["container_id"] = state.containerID;
        j["occupants"] = state.occupants;
        j["capacity"] = state.capacity;
        j["upgrades"] = Json::array();
        for (const char *name : state.upgrades) j["upgrades"].push_back(name);
        j["can_guard"] = state.canGuard;
        j["repair_targets"] = state.repairTargets;
        j["repair_depots"] = state.repairDepots;
        // A production building's current rally point (zeros when none is set).
        j["has_rally"] = state.hasRally;
        j["rally_point"] = Json::array({state.rallyX, state.rallyY, state.rallyZ});
    }
    return j;
}

Json argument(const GameMessage *message, int index)
{
    const GameMessageArgumentType *a = message->getArgument(index);
    Json j = reservedObject(2);
    j["type"] = static_cast<int>(message->getArgumentDataType(index));
    switch (message->getArgumentDataType(index)) {
        case ARGUMENTDATATYPE_INTEGER: j["value"] = a->integer; break;
        case ARGUMENTDATATYPE_REAL: j["value"] = a->real; break;
        case ARGUMENTDATATYPE_BOOLEAN: j["value"] = static_cast<bool>(a->boolean); break;
        case ARGUMENTDATATYPE_OBJECTID: j["value"] = static_cast<unsigned>(a->objectID); break;
        case ARGUMENTDATATYPE_DRAWABLEID: j["value"] = static_cast<unsigned>(a->drawableID); break;
        case ARGUMENTDATATYPE_TEAMID: j["value"] = a->teamID; break;
        case ARGUMENTDATATYPE_LOCATION: j["value"] = position(&a->location); break;
        case ARGUMENTDATATYPE_PIXEL: j["value"] = Json::array({a->pixel.x, a->pixel.y}); break;
        case ARGUMENTDATATYPE_PIXELREGION:
            j["value"] = Json::array({a->pixelRegion.lo.x, a->pixelRegion.lo.y,
                                     a->pixelRegion.hi.x, a->pixelRegion.hi.y}); break;
        case ARGUMENTDATATYPE_TIMESTAMP: j["value"] = a->timestamp; break;
        case ARGUMENTDATATYPE_WIDECHAR: j["value"] = static_cast<unsigned>(a->wChar); break;
        default: throw std::runtime_error("Unknown command argument type");
    }
    return j;
}

Json actionsFor(int player)
{
    ExportTimer timer(EXPORT_ACTIONS);
    Json actions; // No allocation for the many unsampled, command-free ticks.
    for (GameMessage *m = TheCommandList->getFirstMessage(); m; m = m->next()) {
        const GameMessage::Type type = m->getType();
        if (m->getPlayerIndex() != player || type <= GameMessage::MSG_BEGIN_NETWORK_MESSAGES
            || type >= GameMessage::MSG_END_NETWORK_MESSAGES || type == GameMessage::MSG_LOGIC_CRC
            || type == GameMessage::MSG_SET_REPLAY_CAMERA) continue;
        Json action = reservedObject(4);
        action["type_id"] = static_cast<int>(type);
        action["name"] = m->getCommandAsString();
        action["arguments"] = reservedArray(m->getArgumentCount());
        for (int i = 0; i < m->getArgumentCount(); ++i) action["arguments"].push_back(argument(m, i));
        if (type == GameMessage::MSG_DOZER_CONSTRUCT) {
            action["build_result"] = {{"accepted", false}, {"status", "not_dispatched"}};
            pendingBuildCommands.emplace_back(m, std::make_pair(static_cast<size_t>(player), actions.size()));
        }
        if (training_commands::covers(m)) {
            action["command_result"] = {{"resolved", false}, {"reason", "not_dispatched"}};
            pendingResolvedCommands.emplace_back(m, std::make_pair(static_cast<size_t>(player), actions.size()));
        }
        actions.push_back(std::move(action));
    }
    return actions;
}

Region3D extent()
{
    Region3D region;
    TheTerrainLogic->getExtent(&region);
    return region;
}

Coord3D gridPoint(const Region3D &region, int x, int y)
{
    Coord3D p;
    p.x = region.lo.x + (x + 0.5f) * (region.hi.x - region.lo.x) / gridSize;
    p.y = region.lo.y + (y + 0.5f) * (region.hi.y - region.lo.y) / gridSize;
    p.z = 0;
    return p;
}

// Ground distances between the cells of the model's 64 x 64 map grid (scripts/ground_distance.py, user 20 Dec 2026),
// static per map: shortest paths on the pathfinding grid (PATHFIND_CELL_SIZE world units a cell) over clear ground
// and bridges, ignoring structures, water and cliffs block. Computed once per map and cached in the
// -trainingGroundCache directory as <key>.gd, the key hashing the passability grid; the map record names the key.
// File: "GDIST001", int32 side, int32 world units per step, then uint16 [source cell][target cell], row-major cells
// (y*side+x, native orientation), in steps (GROUND_UNREACHABLE: no ground path or no passable point in a cell).
static std::string groundCacheDirectory;
static const int GROUND_SIDE = 64;  // map_side*SCATTER_SCALE/MAP_POOL in scripts/generals_policy.py
static const int GROUND_STEP_UNITS = 2;  // world units per distance step: straight 5 steps (10), diagonal 7 (~14.1)
static const unsigned short GROUND_UNREACHABLE = 0xFFFF;

namespace {
struct PassabilityGrid {
    int x0 = 0, y0 = 0, width = 0, height = 0;
    std::vector<unsigned char> passable;
    bool at(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height && passable[y*width+x]; }
};

PassabilityGrid passabilityGrid(const Region3D &region)
{
    PassabilityGrid grid;
    grid.x0 = static_cast<int>(floorf(region.lo.x/PATHFIND_CELL_SIZE_F));
    grid.y0 = static_cast<int>(floorf(region.lo.y/PATHFIND_CELL_SIZE_F));
    grid.width = static_cast<int>(floorf(region.hi.x/PATHFIND_CELL_SIZE_F))-grid.x0;
    grid.height = static_cast<int>(floorf(region.hi.y/PATHFIND_CELL_SIZE_F))-grid.y0;
    grid.passable.assign(static_cast<size_t>(std::max(grid.width, 0))*std::max(grid.height, 0), 0);
    Pathfinder *pathfinder = TheAI ? TheAI->pathfinder() : nullptr;
    if (!pathfinder) throw std::runtime_error("No pathfinder for ground distances");
    for (int y = 0; y < grid.height; ++y) for (int x = 0; x < grid.width; ++x) {
        const PathfindCell *cell = pathfinder->getCell(LAYER_GROUND, grid.x0+x, grid.y0+y);
        if (!cell) continue;
        const PathfindCell::CellType type = cell->getType();
        // Structures (the start's buildings, civilian buildings) are not terrain: their ground counts as open.
        grid.passable[y*grid.width+x] = type == PathfindCell::CELL_CLEAR || type == PathfindCell::CELL_OBSTACLE
                                        || type == PathfindCell::CELL_RUBBLE;
    }
    // Bridges cross water and chasms: their decks are open ground.
    for (Bridge *bridge = TheTerrainLogic->getFirstBridge(); bridge; bridge = bridge->getNext()) {
        BridgeInfo info;
        bridge->getBridgeInfo(&info);
        const Coord3D corners[4] = {info.fromLeft, info.fromRight, info.toRight, info.toLeft};
        float lo[2] = {corners[0].x, corners[0].y}, hi[2] = {corners[0].x, corners[0].y};
        for (const Coord3D &c : corners) { lo[0] = std::min(lo[0], c.x); lo[1] = std::min(lo[1], c.y);
                                           hi[0] = std::max(hi[0], c.x); hi[1] = std::max(hi[1], c.y); }
        for (int y = static_cast<int>(lo[1]/PATHFIND_CELL_SIZE_F); y <= static_cast<int>(hi[1]/PATHFIND_CELL_SIZE_F); ++y)
            for (int x = static_cast<int>(lo[0]/PATHFIND_CELL_SIZE_F); x <= static_cast<int>(hi[0]/PATHFIND_CELL_SIZE_F); ++x) {
                const float px = (x+.5f)*PATHFIND_CELL_SIZE_F, py = (y+.5f)*PATHFIND_CELL_SIZE_F;
                // Inside the deck's quadrilateral (convex; corners in order): every edge sees the point on one side.
                int sign = 0; bool inside = true;
                for (int i = 0; i < 4 && inside; ++i) {
                    const Coord3D &a = corners[i], &b = corners[(i+1) % 4];
                    const float cross = (b.x-a.x)*(py-a.y)-(b.y-a.y)*(px-a.x);
                    const int s = cross > 0 ? 1 : cross < 0 ? -1 : 0;
                    if (s && sign && s != sign) inside = false;
                    if (s) sign = s;
                }
                const int gx = x-grid.x0, gy = y-grid.y0;
                if (inside && gx >= 0 && gy >= 0 && gx < grid.width && gy < grid.height) grid.passable[gy*grid.width+gx] = 1;
            }
    }
    return grid;
}

std::string groundKey(const PassabilityGrid &grid)
{
    uint64_t hash = 1469598103934665603ull;  // FNV-1a
    auto mix = [&hash](const void *data, size_t size) {
        for (size_t i = 0; i < size; ++i) { hash ^= static_cast<const unsigned char *>(data)[i]; hash *= 1099511628211ull; }
    };
    const int header[6] = {GROUND_SIDE, GROUND_STEP_UNITS, grid.x0, grid.y0, grid.width, grid.height};
    mix(header, sizeof header);
    mix(grid.passable.data(), grid.passable.size());
    char text[17];
    snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(hash));
    return text;
}

// One fine cell per coarse cell: the passable cell nearest its centre, inside it; -1 when it has none.
std::vector<int> groundAnchors(const PassabilityGrid &grid, const Region3D &region)
{
    std::vector<int> anchors(GROUND_SIDE*GROUND_SIDE, -1);
    const float cw = (region.hi.x-region.lo.x)/GROUND_SIDE, ch = (region.hi.y-region.lo.y)/GROUND_SIDE;
    for (int cy = 0; cy < GROUND_SIDE; ++cy) for (int cx = 0; cx < GROUND_SIDE; ++cx) {
        const float wx = region.lo.x+(cx+.5f)*cw, wy = region.lo.y+(cy+.5f)*ch;
        const int fx0 = static_cast<int>(floorf((region.lo.x+cx*cw)/PATHFIND_CELL_SIZE_F))-grid.x0;
        const int fx1 = static_cast<int>(floorf((region.lo.x+(cx+1)*cw-.001f)/PATHFIND_CELL_SIZE_F))-grid.x0;
        const int fy0 = static_cast<int>(floorf((region.lo.y+cy*ch)/PATHFIND_CELL_SIZE_F))-grid.y0;
        const int fy1 = static_cast<int>(floorf((region.lo.y+(cy+1)*ch-.001f)/PATHFIND_CELL_SIZE_F))-grid.y0;
        float best = 1e30f;
        for (int fy = fy0; fy <= fy1; ++fy) for (int fx = fx0; fx <= fx1; ++fx) {
            if (!grid.at(fx, fy)) continue;
            const float dx = (grid.x0+fx+.5f)*PATHFIND_CELL_SIZE_F-wx, dy = (grid.y0+fy+.5f)*PATHFIND_CELL_SIZE_F-wy;
            if (dx*dx+dy*dy < best) { best = dx*dx+dy*dy; anchors[cy*GROUND_SIDE+cx] = fy*grid.width+fx; }
        }
    }
    return anchors;
}

// Dial's algorithm (integer steps 5 and 7; no corner cutting) from every anchor: the table's rows.
std::vector<unsigned short> groundTable(const PassabilityGrid &grid, const std::vector<int> &anchors)
{
    const int cells = GROUND_SIDE*GROUND_SIDE, size = grid.width*grid.height;
    std::vector<unsigned short> table(static_cast<size_t>(cells)*cells, GROUND_UNREACHABLE);
    std::vector<std::vector<int>> targets(size);
    for (int c = 0; c < cells; ++c) if (anchors[c] >= 0) targets[anchors[c]].push_back(c);
    std::atomic<int> next(0);
    auto work = [&]() {
        std::vector<uint32_t> distance(size);
        std::vector<std::vector<int>> buckets(8);
        for (int source; (source = next++) < cells;) {
            if (anchors[source] < 0) continue;
            std::fill(distance.begin(), distance.end(), UINT32_MAX);
            unsigned short *row = &table[static_cast<size_t>(source)*cells];
            distance[anchors[source]] = 0;
            buckets[0].push_back(anchors[source]);
            size_t pending = 1;
            for (uint32_t d = 0; pending; ++d) {
                std::vector<int> &bucket = buckets[d % 8];
                while (!bucket.empty()) {
                    const int i = bucket.back(); bucket.pop_back(); --pending;
                    if (distance[i] != d) continue;
                    for (int c : targets[i]) row[c] = static_cast<unsigned short>(std::min<uint32_t>(d, GROUND_UNREACHABLE-1));
                    const int x = i % grid.width, y = i / grid.width;
                    for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                        if (!dx && !dy) continue;
                        if (!grid.at(x+dx, y+dy)) continue;
                        if (dx && dy && (!grid.at(x+dx, y) || !grid.at(x, y+dy))) continue;
                        const uint32_t nd = d+(dx && dy ? 7 : 5);
                        const int j = (y+dy)*grid.width+x+dx;
                        if (nd < distance[j]) { distance[j] = nd; buckets[nd % 8].push_back(j); ++pending; }
                    }
                }
            }
        }
    };
    // A headless engine runs its allocator without locks (WinMain: one thread). The workers allocate, so lock it while
    // they run; the main thread only waits for them.
    struct AllocatorLocks {
        CriticalSection dma, pool;
        CriticalSection *savedDma, *savedPool;
        AllocatorLocks() : savedDma(TheDmaCriticalSection), savedPool(TheMemoryPoolCriticalSection) {
            if (!savedDma) TheDmaCriticalSection = &dma;
            if (!savedPool) TheMemoryPoolCriticalSection = &pool;
        }
        ~AllocatorLocks() { TheDmaCriticalSection = savedDma; TheMemoryPoolCriticalSection = savedPool; }
    } locks;
    const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < threads; ++t) pool.emplace_back(work);
    work();
    for (std::thread &t : pool) t.join();
    return table;
}

// The map's ground-distance key, computing and caching its table first if the cache lacks it. Empty without a cache.
std::string groundDistanceKey(const Region3D &region)
{
    if (groundCacheDirectory.empty()) return std::string();
    const PassabilityGrid grid = passabilityGrid(region);
    const std::string key = groundKey(grid);
    const std::filesystem::path directory(groundCacheDirectory), path = directory/(key+".gd");
    if (std::filesystem::exists(path)) return key;
    const std::vector<unsigned short> table = groundTable(grid, groundAnchors(grid, region));
    std::filesystem::create_directories(directory);
    // Several exporters may compute the same map at once: each writes its own file and renames it into place.
    const std::filesystem::path temporary = directory/(key+".gd."+std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()))
        +"."+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".tmp");
    {
        std::ofstream out(temporary, std::ios::binary);
        const int32_t header[2] = {GROUND_SIDE, GROUND_STEP_UNITS};
        out.write("GDIST001", 8);
        out.write(reinterpret_cast<const char *>(header), sizeof header);
        out.write(reinterpret_cast<const char *>(table.data()), static_cast<std::streamsize>(table.size()*sizeof(unsigned short)));
        if (!out) throw std::runtime_error("Cannot write the ground-distance table");
    }
    std::error_code error;
    std::filesystem::rename(temporary, path, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        if (!std::filesystem::exists(path)) throw std::runtime_error("Cannot store the ground-distance table");
    }
    return key;
}
}  // namespace

Json mapFeatures()
{
    const Region3D region = extent();
    Json heights = reservedArray(gridSize*gridSize), cliffs = reservedArray(gridSize*gridSize);
    for (int y = 0; y < gridSize; ++y) for (int x = 0; x < gridSize; ++x) {
        const Coord3D p = gridPoint(region, x, y);
        heights.push_back(TheTerrainLogic->getGroundHeight(p.x, p.y));
        cliffs.push_back(static_cast<bool>(TheTerrainLogic->isCliffCell(p.x, p.y)));
    }
    Json sources = Json::array();
    // Resource locations are static, public map information. Do not export
    // remaining supplies, player-owned sources, or any opponent objects here.
    for (Object *o = TheGameLogic->getFirstObject(); o; o = o->getNextObject())
        if (o->isKindOf(KINDOF_SUPPLY_SOURCE) && (!o->getControllingPlayer()
            || o->getControllingPlayer()->getPlayerIndex() < 2))
            sources.push_back({{"id", static_cast<unsigned>(o->getID())}, {"type", o->getTemplate()->getName().str()},
                               {"position", position(o->getPosition())}});
    // Tech buildings (derricks, refineries, artillery platforms, hospitals...): where they stand and whether they pay
    // out (an oil derrick's AutoDepositUpdate). Static map knowledge, as the supply locations; owners are not exported.
    Json tech = Json::array();
    static const NameKeyType autoDeposit = NAMEKEY("AutoDepositUpdate");
    for (Object *o = TheGameLogic->getFirstObject(); o; o = o->getNextObject())
        if (o->isKindOf(KINDOF_TECH_BUILDING))
            tech.push_back({{"id", static_cast<unsigned>(o->getID())}, {"type", o->getTemplate()->getName().str()},
                            {"position", position(o->getPosition())},
                            {"income", o->findUpdateModule(autoDeposit) != nullptr}});
    // The map's start positions (Player_N_Start waypoints): public, the lobby preview shows them. Relative positions
    // read the enemy's start from them on two-start maps (scripts/relative_positions.py, 20 Dec 2026).
    Json starts = Json::array();
    for (int i = 1; i <= MAX_SLOTS; ++i) {
        AsciiString name;
        name.format("Player_%d_Start", i);
        if (const Waypoint *w = TheTerrainLogic->getWaypointByName(name)) starts.push_back(position(w->getLocation()));
    }
    Json result = reservedObject(10);
    result["record"] = "map";
    result["start_positions"] = std::move(starts);
    // Ground distances: the cached table's key (absent without -trainingGroundCache).
    const std::string groundKeyText = groundDistanceKey(region);
    if (!groundKeyText.empty()) result["ground_distance"] = {{"key", groundKeyText}, {"side", GROUND_SIDE},
                                                            {"step_units", GROUND_STEP_UNITS}};
    result["grid_size"] = gridSize;
    result["supply_sources"] = std::move(sources);
    result["tech_buildings"] = std::move(tech);
    result["extent_low"] = position(&region.lo);
    result["extent_high"] = position(&region.hi);
    result["height"] = std::move(heights);
    result["cliff"] = std::move(cliffs);
    return result;
}

// The factions whose players are exported: every playable side (22 Dec 2026, user; China only before), learned through
// their vanilla twins. -trainingPlayers (or a server job's "players") narrows them to lobby slots, so a game's
// low-rated player is left out.
static const char *const EXPORTED_FACTIONS[] = {
    "FactionChina", "FactionChinaTankGeneral", "FactionChinaNukeGeneral", "FactionChinaInfantryGeneral",
    "FactionAmerica", "FactionAmericaAirForceGeneral", "FactionAmericaLaserGeneral",
    "FactionAmericaSuperWeaponGeneral",
    "FactionGLA", "FactionGLAToxinGeneral", "FactionGLADemolitionGeneral", "FactionGLAStealthGeneral"};
static unsigned exportedSlots = 0;  // bit per lobby slot, 0: all; replays only (live exports take every player)

// The lobby slot a player was created from ("player<slot>", as PlayerList::assignSlotIndices), else -1.
static int lobbySlot(const Player *p)
{
    for (int slot = 0; slot < MAX_SLOTS; ++slot) {
        AsciiString name;
        name.format("player%d", slot);
        if (p->getPlayerNameKey() == TheNameKeyGenerator->nameToKey(name)) return slot;
    }
    return -1;
}

static Bool exportedFaction(Player *p)
{
    if (!p || !p->getPlayerTemplate()) return FALSE;
    const char *name = p->getPlayerTemplate()->getName().str();
    if (allPlayersExport) return p->isPlayableSide() && strcmp(name, "FactionObserver") != 0;
    if (std::none_of(std::begin(EXPORTED_FACTIONS), std::end(EXPORTED_FACTIONS),
                     [name](const char *faction) { return !strcmp(name, faction); })) return FALSE;
    if (!exportedSlots || liveExport) return TRUE;
    const int slot = lobbySlot(p);
    return slot >= 0 && (exportedSlots >> slot & 1);
}

void mapRecord()
{
    // Replay setup loads map.ini after Begin. Resolve its final template
    // overrides before declaring the exact classes that the encoder excludes.
    pendingHeader["observation_policy"] = observationPolicy();
    // The exported players are known now: name their factions, in EXPORTED_FACTIONS order. A replay
    // with only vanilla China players keeps exactly "FactionChina", as before.
    std::string factions;
    for (const char *faction : EXPORTED_FACTIONS) {
        Bool present = FALSE;
        for (int i = 0; i < ThePlayerList->getPlayerCount() && !present; ++i) {
            Player *p = ThePlayerList->getNthPlayer(i);
            present = exportedFaction(p) && !strcmp(p->getPlayerTemplate()->getName().str(), faction);
        }
        if (present) factions += (factions.empty() ? "" : ",") + std::string(faction);
    }
    if (!factions.empty()) pendingHeader["controlled_faction"] = factions;
    Json slots = Json::object();
    for (int i = 0; i < ThePlayerList->getPlayerCount(); ++i) {
        Player *p = ThePlayerList->getNthPlayer(i);
        if (exportedFaction(p) && lobbySlot(p) >= 0) slots[std::to_string(i)] = lobbySlot(p);
    }
    pendingHeader["player_slots"] = std::move(slots);
    if (allPlayersExport) {
        pendingHeader["controlled_faction"] = "all";
        pendingHeader["template_info"] = templateInfo();  // after map.ini overrides
    }
    write(pendingHeader);
    pendingHeader = Json();
    write(mapFeatures());
    mapWritten = true;
}

// Progress from the current rank's skill-point threshold to the next one, in [0, 1); 0 at the top rank or the
// game's rank cap (the cap holds the points at the cap level's threshold). Feature review, 26 Nov 2026.
float rankProgress(const Player *player)
{
    const Int down = player->getSkillPointsLevelDown(), up = player->getSkillPointsLevelUp();
    if (up == INT_MAX || up <= down) return 0.0f;
    const float progress = static_cast<float>(player->getSkillPoints()-down)/static_cast<float>(up-down);
    return progress < 0.0f ? 0.0f : progress < 1.0f ? progress : 0.999999f;
}

Json observation(Player *player, unsigned frame, Json result = Json())
{
    ExportTimer timer(EXPORT_OBSERVATION);
    const int index = static_cast<int>(player->getPlayerIndex());
    if (!result.is_object()) result = reservedObject(10);
    Json own = std::move(result["own_entities"]), known = std::move(result["known_nonowned_entities"]);
    if (!own.is_array()) own = Json::array();
    if (!known.is_array()) known = Json::array();
    size_t owned = 0;
    ObservationLookups &lookups = observationLookups;
    lookups.commandSets.clear();
    lookups.docks.clear();
    {
        ExportTimer timer(EXPORT_DOCK_SCAN);
        // canDockAt first requires a DockUpdateInterface, and TrainingCanDock
        // a live, owned or visible target. Share those necessary tests across
        // actors, preserving world-list order and the final engine legality check.
        lookups.commandTargets.clear();
        for (Object *target = TheGameLogic->getFirstObject(); target; target = target->getNextObject()) {
            if (!retainedEntity(target)) continue;
            bool dock = false;
            for (BehaviorModule **module = target->getBehaviorModules(); *module; ++module)
                if ((*module)->getDockUpdateInterface()) {
                    dock = true;
                    break;
                }
            const bool seen = !target->isEffectivelyDead()
                && (target->getControllingPlayer() == player || TrainingObjectVisibleTo(target, index));
            if (dock && seen) lookups.docks.push_back(target);
            if (seen && !target->isDestroyed()) lookups.commandTargets.add(target, dock);
        }
    }
    auto &memory = sightings[index];
    ExportTimer flags(EXPORT_SIGHTING_FLAGS);
    const auto hide = [](Sighting &entry) {
        entry.visible = false; entry.value["visible"] = false;
        // A fog ghost shows no current activity.
        entry.value["firing"] = false; entry.value["poisoned"] = false; entry.value["burning"] = false;
        entry.value["morale"] = 0;
        entry.value["capturable"] = false;  // as the direct capture (it was left set here until v13)
        setVisibleStatus(entry.value, VisibleStatus());
    };
    for (auto &entry : memory) hide(entry);
    flags.stop();
    refreshDrawnAbilityTargets();
    ExportTimer world(EXPORT_WORLD_SCAN);
    for (Object *o = TheGameLogic->getFirstObject(); o; o = o->getNextObject()) {
        if (!retainedEntity(o)) continue;
        if (!observedAlive(o)) continue;
        const bool isOwned = o->getControllingPlayer() == player;
        if (isOwned) {
            Json &slot = arraySlot(own, owned++);
            slot = entity(o, true, frame, lookups, std::move(slot));
            slot["capturable"] = capturableBy(o, player);
            setVisibleStatus(slot, visibleStatus(o, player, frame));
            const unsigned id = static_cast<unsigned>(o->getID());
            const auto found = training_sightings::find(memory, id);
            if (found != memory.end() && found->id == id) memory.erase(found);
        } else {
            const unsigned id = static_cast<unsigned>(o->getID());
            auto found = training_sightings::find(memory, id);
            const bool known = found != memory.end() && found->id == id;
            const bool seen = TrainingObjectVisibleTo(o, index);
            if (!seen && (known || !drawnInFog(o, player))) continue;
            if (!known) found = memory.emplace(found);
            found->id = id;
            found->visible = true;
            if (found->type != o->getTemplate()) {
                found->type = o->getTemplate();
                found->persistent = persistentSightingTemplate(found->type);
            }
            found->value = entity(o, false, frame, lookups, std::move(found->value));
            const ThingTemplate *shown = apparentTemplate(o, player);
            if (shown != o->getTemplate()) {
                float health = found->value["health"].get<float>(), maximum = found->value["max_health"].get<float>();
                apparentHealth(shown, o, health, maximum);
                setString(found->value["type"], shown->getName().str());
                found->value["health"] = health; found->value["max_health"] = maximum;
            }
            found->value["capturable"] = capturableBy(o, player);
            setVisibleStatus(found->value, visibleStatus(o, player, frame));
            if (!seen) hide(*found);
        }
    }
    world.stop();
    // Pruning depends on observed visibility, the observer's own shroud and static template metadata only.
    temporarySightingsForgotten[index] += static_cast<unsigned>(training_sightings::forgetHiddenTemporary(memory));
    temporarySightingsForgotten[index] += static_cast<unsigned>(training_sightings::forgetRevealedHidden(memory,
        [index](const auto &entry) {
            const Json &p = entry.value["position"];
            const Coord3D where{p[0].get<float>(), p[1].get<float>(), p[2].get<float>()};
            return ThePartitionManager->getShroudStatusForPlayer(index, &where) == CELLSHROUD_CLEAR;
        }));
    ExportTimer copy(EXPORT_SIGHTING_COPY);
    own.get_ref<Json::array_t &>().resize(owned);
    size_t remembered = 0;
    for (const auto &entry : memory) reuseJson(arraySlot(known, remembered++), entry.value);
    known.get_ref<Json::array_t &>().resize(remembered);
    copy.stop();
    ExportTimer grid(EXPORT_VISIBILITY_GRID);
    Json visibility = std::move(result["visibility_grid"]);
    if (!visibility.is_array()) visibility = reservedArray(gridSize*gridSize);
    visibility.get_ref<Json::array_t &>().resize(gridSize*gridSize);
    const Region3D region = extent();
    for (int y = 0; y < gridSize; ++y) for (int x = 0; x < gridSize; ++x) {
        const Coord3D p = gridPoint(region, x, y);
        visibility[y*gridSize+x] = static_cast<int>(ThePartitionManager->getShroudStatusForPlayer(index, &p));
    }
    grid.stop();
    ExportTimer assembly(EXPORT_OBSERVATION_ASSEMBLY);
    Json playerState = std::move(result["player"]);
    if (!playerState.is_object()) playerState = reservedObject(10);
    playerState["index"] = index;
    setString(playerState["faction"], player->getPlayerTemplate()->getName().str());
    playerState["cash"] = player->getMoney()->countMoney();
    playerState["power_production"] = player->getEnergy()->getProduction();
    playerState["power_consumption"] = player->getEnergy()->getConsumption();
    playerState["radar"] = static_cast<bool>(player->hasRadar());
    playerState["rank"] = player->getRankLevel();
    playerState["skill_points"] = player->getSkillPoints();
    playerState["rank_progress"] = rankProgress(player);
    playerState["science_points"] = player->getSciencePurchasePoints();
    playerState["dead"] = static_cast<bool>(player->isPlayerDead());
    auto &commands = lookups.player;
    training_commands::playerCommands(player, commands);
    for (const auto &field : {std::make_pair("sciences", &commands.sciences),
                              std::make_pair("purchasable_sciences", &commands.purchasableSciences),
                              std::make_pair("upgrades", &commands.upgrades)}) {
        playerState[field.first] = Json::array();
        for (const char *name : *field.second) playerState[field.first].push_back(name);
    }
    result["player"] = std::move(playerState);
    result["own_entities"] = std::move(own);
    result["known_nonowned_entities"] = std::move(known);
    result["visibility_grid"] = std::move(visibility);
    result["observation_policy_version"] = 13;
    {
        Json effects = Json::array();
        for (Object *o = TheGameLogic->getFirstObject(); o; o = o->getNextObject()) {
            const int kind = effectKind(o);
            if (kind == EFFECT_NONE || o->isEffectivelyDead() || o->isDestroyed()) continue;
            if (o->getControllingPlayer() != player && !TrainingObjectVisibleTo(o, index)) continue;
            const Player *owner = o->getControllingPlayer();
            const Coord3D velocity = effectVelocity(o);
            effects.push_back({{"id", static_cast<unsigned>(o->getID())}, {"type", o->getTemplate()->getName().str()},
                               {"owner", owner ? static_cast<int>(owner->getPlayerIndex()) : -1},
                               {"kind", effectName(kind)}, {"position", position(o->getPosition())},
                               {"velocity", {velocity.x, velocity.y, velocity.z}},
                               {"radius", o->getGeometryInfo().getBoundingCircleRadius()}});
        }
        result["effects"] = std::move(effects);
        Json superweapons = Json::array();
        publicSuperweapons([&](const Player *owner, const char *power, int seconds, bool ready) {
            superweapons.push_back({{"owner", static_cast<int>(owner->getPlayerIndex())}, {"power", power},
                                    {"ready_seconds", seconds}, {"ready", ready}});
        });
        result["superweapons"] = std::move(superweapons);
        Json plans = Json::array();
        for (Object *o = TheGameLogic->getFirstObject(); o; o = o->getNextObject())
            if (const int plan = deployedBattlePlan(o))
                plans.push_back({{"owner", static_cast<int>(o->getControllingPlayer()->getPlayerIndex())}, {"plan", plan}});
        result["battle_plans"] = std::move(plans);
        Json cues = Json::array();
        audibleCues(player, frame, [&](const PowerCue &cue, unsigned ticks, const Coord3D *where) {
            cues.push_back({{"power", cue.power}, {"owner", cue.owner}, {"ticks_since", ticks},
                            {"position", where ? position(where) : Json()}});
        });
        result["audio_cues"] = std::move(cues);
    }
    result["template_stats"] = templateStats(index);
    result["last_submission"] = commandContext(submissions, player, frame, std::move(result["last_submission"]));
    result["last_validation"] = commandContext(validations, player, frame, std::move(result["last_validation"]));
    return result;
}

#include "Common/TrainingDirectCapture.h"

// Live exports (self-play, liveExport): each is a context holding everything one export owns: its observation
// memory, file, writer, pending rows, counters and settings. A hook swaps a context into the globals, runs the same
// code a replay playback runs, and swaps it back; outside a scope the globals hold the live loop's own memory, which
// the exports never touch. Everything else the capture reads is the game's state, fed by the same events for all
// (submissions, power cues), or a pure cache. Every binaryWriter refers to the global `output`; a writer only
// writes while its own context (and so its own stream) is swapped in.
struct ExportContext {
    std::array<Sightings, MAX_PLAYER_COUNT> sightings;
    std::array<std::vector<DirectSighting>, MAX_PLAYER_COUNT> directSightings;
    TemplateCatalog armsCatalog;
    std::array<Json, MAX_PLAYER_COUNT> validations;  // live feedback only: a replay has none
    std::array<unsigned, MAX_PLAYER_COUNT> observedSightingRemovals{}, temporarySightingsForgotten{};
    std::filesystem::path temporaryPath, finalPath;
    std::ofstream output;
    bool binaryFormat = false;
    std::unique_ptr<training_binary::Writer<Json>> binaryWriter;
    std::array<training_binary::Buffer, MAX_PLAYER_COUNT> pendingDirectBuffers;
    std::unique_ptr<RecordWriter> recordWriter;
    Json pendingHeader;
    int intervalMilliseconds = 100;
    bool active = false, failed = false, mapWritten = false, scheduledQuietCapture = false, allPlayersExport = false;
    bool fullPlacementMask = false;
    std::array<QuietDirective, MAX_PLAYER_COUNT> quietDirectives;
    std::array<Json, MAX_PLAYER_COUNT> pendingSamples;
    std::array<unsigned, MAX_PLAYER_COUNT> pendingPlayers{};
    size_t pendingCount = 0;
    std::vector<std::pair<const GameMessage *, std::pair<size_t, size_t>>> pendingBuildCommands, pendingResolvedCommands;
    unsigned samples = 0, commands = 0, waitSamples = 0, crcMessages = 0;
    std::array<std::optional<unsigned>, MAX_PLAYER_COUNT> lastSample, lastCommand;
    std::array<std::vector<unsigned>, MAX_PLAYER_COUNT> replaySelection;
    std::array<std::array<std::vector<unsigned>, 10>, MAX_PLAYER_COUNT> replayTeams;
};
constexpr int LIVE_EXPORTS = 2;  // the training rows and the critic's snapshots
std::array<ExportContext, LIVE_EXPORTS> liveExports;

void swapExportContext(ExportContext &c)
{
    using std::swap;
    swap(sightings, c.sightings); swap(directSightings, c.directSightings); swap(armsCatalog, c.armsCatalog);
    swap(validations, c.validations);
    swap(observedSightingRemovals, c.observedSightingRemovals);
    swap(temporarySightingsForgotten, c.temporarySightingsForgotten);
    swap(temporaryPath, c.temporaryPath); swap(finalPath, c.finalPath); swap(output, c.output);
    swap(binaryFormat, c.binaryFormat); swap(binaryWriter, c.binaryWriter);
    swap(pendingDirectBuffers, c.pendingDirectBuffers); swap(recordWriter, c.recordWriter);
    swap(pendingHeader, c.pendingHeader); swap(intervalMilliseconds, c.intervalMilliseconds);
    swap(active, c.active); swap(failed, c.failed); swap(mapWritten, c.mapWritten);
    swap(scheduledQuietCapture, c.scheduledQuietCapture); swap(allPlayersExport, c.allPlayersExport);
    swap(fullPlacementMask, c.fullPlacementMask); swap(quietDirectives, c.quietDirectives);
    swap(pendingSamples, c.pendingSamples); swap(pendingPlayers, c.pendingPlayers); swap(pendingCount, c.pendingCount);
    swap(pendingBuildCommands, c.pendingBuildCommands); swap(pendingResolvedCommands, c.pendingResolvedCommands);
    swap(samples, c.samples); swap(commands, c.commands); swap(waitSamples, c.waitSamples);
    swap(crcMessages, c.crcMessages); swap(lastSample, c.lastSample); swap(lastCommand, c.lastCommand);
    swap(replaySelection, c.replaySelection); swap(replayTeams, c.replayTeams);
}

struct ExportContextScope {
    ExportContext &context;
    explicit ExportContextScope(ExportContext &c) : context(c) { swapExportContext(context); }
    ~ExportContextScope() { swapExportContext(context); }
};

// Run `body` once per active live export, inside its context; in a replay playback, once on the globals.
template<class Body> void forEachExport(Body body)
{
    if (!liveExport) { body(); return; }
    for (ExportContext &c : liveExports)
        if (c.active) { ExportContextScope scope(c); body(); }
}
} // namespace

Bool TrainingExportProfilingEnabled() { return profileExport; }
void TrainingExportProfilePlacement(TrainingPlacementProfilePart part, double seconds)
{
    auto &counter = exportCounters[EXPORT_PLACEMENT_OVERLAP + static_cast<int>(part)];
    counter.seconds += seconds;
    ++counter.calls;
}

void TrainingExportProfileCommands(TrainingCommandsProfilePart part, double seconds)
{
    auto &counter = exportCounters[EXPORT_COMMAND_BUTTONS + static_cast<int>(part)];
    counter.seconds += seconds;
    ++counter.calls;
}

Bool TrainingObjectVisibleTo(const Object *object, Int playerIndex)
{
    ExportTimer timer(EXPORT_VISIBILITY_CHECK);
    const Player *viewer = ThePlayerList->getNthPlayer(playerIndex);
    if (!object || !viewer || !observedAlive(object)) return FALSE;
    if (object->getControllingPlayer() == viewer) return TRUE;
    if (!crateDrawnFor(object, viewer)) return FALSE;
    // Contained objects have no partition data and report CLEAR as a fallback.
    // Visibility of the transport/building does not reveal its occupants.
    if (object->getContainedBy()) return FALSE;
    const ObjectShroudStatus shroud = object->getShroudedStatus(playerIndex);
    if (shroud != OBJECTSHROUD_CLEAR && shroud != OBJECTSHROUD_PARTIAL_CLEAR) return FALSE;
    if (StealthUpdate *stealth = object->getStealth()) {
        // The engine makes detection visible globally, but each viewer still
        // needs current shroud visibility. Never query the observed/local player.
        const StealthLookType look = stealth->getStealthLookForPlayer(viewer);
        // Disguises need an apparent-identity contract; do not disclose real IDs.
        return look != STEALTHLOOK_INVISIBLE && look != STEALTHLOOK_DISGUISED_ENEMY;
    }
    return !object->testStatus(OBJECT_STATUS_STEALTHED) || object->testStatus(OBJECT_STATUS_DETECTED)
        || viewer->getRelationship(object->getTeam()) == ALLIES;
}

void TrainingObservationReset()
{
    for (auto &memory : sightings) memory.clear();
    for (auto &memory : directSightings) memory.clear();
    armsCatalog.reset();
    observedSightingRemovals.fill(0); temporarySightingsForgotten.fill(0);
    submissions.fill(Json()); validations.fill(Json());
    liveObservations.fill(Json());
    liveBinaryWriter.reset();
    liveBinaryBuffer.clear();
    observationLookups.commandSets.clear(); observationLookups.docks.clear();
    std::fill(retainedTemplates.begin(), retainedTemplates.end(), RetainedTemplate{});
    std::fill(effectTemplates.begin(), effectTemplates.end(), std::make_pair(static_cast<const ThingTemplate *>(nullptr), static_cast<int>(EFFECT_NONE)));
    powerCues.clear();
    directScratch.gridCells.clear();
}

// Event hooks feed live observations too: headless export and self-play, and a model
// playing in a window (-selfPlay -win or the Skirmish Neural AI slot). Ordinary games skip them.
static bool observingEvents()
{
    return TheGlobalData && (TheGlobalData->m_headless || SelfPlayIsEnabled() || SelfPlayIsSkirmishActorActive());
}

void TrainingObserveObjectRemoval(const Object *object)
{
    if (!observingEvents() || !ThePlayerList || !object) return;
    const unsigned id = static_cast<unsigned>(object->getID());
    const auto retire = [object, id] {
        for (int player = 0; player < MAX_PLAYER_COUNT; ++player)
            if (training_sightings::retireObserved(sightings[player], directSightings[player], id,
                [object, player] { return TrainingObjectVisibleTo(object, player); }))
                ++observedSightingRemovals[player];
    };
    retire();
    if (liveExport)  // each live export's memory sees the same removal
        for (ExportContext &c : liveExports)
            if (c.active) { ExportContextScope scope(c); retire(); }
}

void TrainingObserveSpecialPower(const Object *source, const SpecialPowerTemplate *power, const Coord3D *target)
{
    if (!observingEvents() || !ThePlayerList || !source || !power) return;
    const Player *owner = source->getControllingPlayer();
    if (!owner) return;
    const unsigned frame = TheGameLogic->getFrame();
    powerCues.erase(std::remove_if(powerCues.begin(), powerCues.end(), [frame](const PowerCue &cue) {
        return cue.frame > frame || frame-cue.frame > CUE_SECONDS*LOGICFRAMES_PER_SECOND;
    }), powerCues.end());
    PowerCue cue;
    cue.frame = frame;
    cue.owner = static_cast<int>(owner->getPlayerIndex());
    cue.power = power->getName().str();
    cue.source = *source->getPosition();
    cue.sourceAudience = soundAudience(power->getInitiateSound());
    if (target) {
        cue.hasTarget = true;
        cue.target = *target;
        cue.targetAudience = soundAudience(power->getInitiateAtTargetSound());
    }
    // EVA announces superweapon launches to every player (SpecialPowerModule::aboutToDoSpecialPower).
    switch (power->getSpecialPowerType()) {
    case SPECIAL_PARTICLE_UPLINK_CANNON: case SUPW_SPECIAL_PARTICLE_UPLINK_CANNON: case LAZR_SPECIAL_PARTICLE_UPLINK_CANNON:
    case SPECIAL_NEUTRON_MISSILE: case NUKE_SPECIAL_NEUTRON_MISSILE: case SUPW_SPECIAL_NEUTRON_MISSILE:
    case SPECIAL_SCUD_STORM:
        cue.announced = true; break;
    default: break;
    }
    powerCues.push_back(std::move(cue));
}

void TrainingObserveCommand(const GameMessage *message, const AIGroup *selection)
{
    if (!observingEvents()) return;
    const GameMessage::Type type = message->getType();
    // The contiguous gameplay region excludes all selection/hotkey bookkeeping.
    if (type < GameMessage::MSG_DO_ATTACKSQUAD || type > GameMessage::MSG_ENABLE_RETALIATION_MODE) return;
    if (type == GameMessage::MSG_AREA_SELECTION_DEPRECATED || type == GameMessage::MSG_SET_REPLAY_CAMERA
        || type == GameMessage::MSG_LOGIC_CRC || type == GameMessage::MSG_CLEAR_INGAME_POPUP_MESSAGE
        || type == GameMessage::MSG_PLACE_BEACON || type == GameMessage::MSG_REMOVE_BEACON
        || type == GameMessage::MSG_SET_BEACON_TEXT) return;
    Player *owner = ThePlayerList->getNthPlayer(message->getPlayerIndex());
    if (!owner) return;
    // Upgrades, abilities, garrison and promotions: one canonical action from
    // the dispatcher's real selection, before the message executes.
    Json resolved;
    if (training_commands::covers(message)) {
        std::string reason;
        training_commands::Json action;
        if (training_commands::resolve(message, selection, action, reason)) resolved = Json::parse(action.dump());
        else if (reason.empty()) reason = "unresolved";
        forEachExport([&] {
            if (!active || failed) return;
            const auto found = std::find_if(pendingResolvedCommands.begin(), pendingResolvedCommands.end(),
                [message](const auto &entry) { return entry.first == message; });
            if (found != pendingResolvedCommands.end()) try {
                Json result = resolved.is_null() ? Json{{"resolved", false}, {"reason", reason}}
                                                 : Json{{"resolved", true}, {"action", resolved}};
                pendingSamples.at(found->second.first)["actions"].at(found->second.second)["command_result"] = std::move(result);
            } catch (const std::exception &e) {
                failed = true;
                printf("Training command resolution capture failed: %s\n", e.what());
            }
        });
    }
    Json j = std::move(submissions[owner->getPlayerIndex()]);
    if (!j.is_object()) j = reservedObject(8);
    j["available"] = true;
    j["frame"] = TheGameLogic->getFrame();
    setString(j["kind"], "other");
    if (!j["actors"].is_array()) j["actors"] = Json::array();
    j["actors"].clear();
    j["target"] = taskStatus("none", std::move(j["target"]));
    setString(j["result"], "submitted");
    if (selection) {
        j["actors"].get_ref<Json::array_t &>().reserve(selection->getAllIDs().size());
        for (ObjectID id : selection->getAllIDs()) j["actors"].push_back(static_cast<unsigned>(id));
    }
    int point = -1, target = -1, what = -1;
    switch (type) {
    case GameMessage::MSG_DO_MOVETO: setString(j["kind"], "move"); point = 0; break;
    case GameMessage::MSG_DO_ATTACKMOVETO: setString(j["kind"], "attack_move"); point = 0; break;
    case GameMessage::MSG_DO_ATTACK_OBJECT: setString(j["kind"], "attack"); target = 0; break;
    case GameMessage::MSG_DOCK: setString(j["kind"], "dock"); target = 0; break;
    case GameMessage::MSG_RESUME_CONSTRUCTION: setString(j["kind"], "resume_construction"); target = 0; break;
    case GameMessage::MSG_DO_STOP: setString(j["kind"], "stop"); break;
    case GameMessage::MSG_SELL: setString(j["kind"], "sell"); break;
    case GameMessage::MSG_DOZER_CONSTRUCT: setString(j["kind"], "build"); point = 1; what = 0; break;
    case GameMessage::MSG_QUEUE_UNIT_CREATE: setString(j["kind"], "train"); what = 0; break;
    case GameMessage::MSG_SET_RALLY_POINT:
        setString(j["kind"], "rally"); point = 1;
        arraySlot(j["actors"], 0) = static_cast<unsigned>(message->getArgument(0)->objectID);
        j["actors"].get_ref<Json::array_t &>().resize(1); break;
    default: break;
    }
    if (resolved.is_object()) {
        // Canonical actors, target and position; the raw message layouts vary.
        setString(j["kind"], resolved["kind"].get_ref<const std::string &>());
        j["actors"].clear();
        if (resolved.contains("units")) for (const Json &id : resolved["units"]) j["actors"].push_back(id);
        if (resolved.contains("producer")) j["actors"].push_back(resolved["producer"]);
        if (resolved.contains("target"))
            j["target"] = taskReference(static_cast<ObjectID>(resolved["target"].get<unsigned>()), owner, std::move(j["target"]));
        if (resolved.contains("position")) reuseJson(j["position"], resolved["position"]);
        else j.erase("position");
        j.erase("template");
        submissions[owner->getPlayerIndex()] = std::move(j);
        return;
    }
    if (point >= 0 && message->getArgumentCount() > point && message->getArgumentDataType(point) == ARGUMENTDATATYPE_LOCATION)
        j["position"] = position(&message->getArgument(point)->location, std::move(j["position"]));
    else j.erase("position");
    if (target >= 0 && message->getArgumentCount() > target && message->getArgumentDataType(target) == ARGUMENTDATATYPE_OBJECTID)
        j["target"] = taskReference(message->getArgument(target)->objectID, owner, std::move(j["target"]));
    if (what >= 0 && message->getArgumentCount() > what && message->getArgumentDataType(what) == ARGUMENTDATATYPE_INTEGER) {
        const ThingTemplate *t = TheThingFactory->findByTemplateID(message->getArgument(what)->integer);
        if (t) setString(j["template"], t->getName().str());
        else j.erase("template");
    } else j.erase("template");
    submissions[owner->getPlayerIndex()] = std::move(j);
}

void TrainingObserveValidation(Int player, const std::string &feedback)
{
    const Json result = Json::parse(feedback);
    const Json &action = result.at("action");
    if (!action.is_object()) return;
    Player *owner = ThePlayerList->getNthPlayer(player);
    Json j = std::move(validations.at(player));
    if (!j.is_object()) j = reservedObject(9);
    j["available"] = true;
    j["frame"] = TheGameLogic->getFrame();
    if (action.contains("kind") && action["kind"].is_string())
        setString(j["kind"], action["kind"].get_ref<const std::string &>());
    else setString(j["kind"], "other");
    if (!j["actors"].is_array()) j["actors"] = Json::array();
    j["actors"].clear();
    j["target"] = taskStatus("none", std::move(j["target"]));
    setString(j["result"], result.at("accepted").get<bool>() ? "accepted" : "rejected");
    auto addActor = [&](const Json &id) {
        if (!id.is_number_unsigned() && !id.is_number_integer()) return;
        Object *o = TheGameLogic->findObjectByID(static_cast<ObjectID>(id.get<unsigned>()));
        if (o && o->getControllingPlayer() == owner) j["actors"].push_back(id);
    };
    if (action.contains("units") && action["units"].is_array())
        for (const Json &id : action["units"]) addActor(id);
    for (const char *key : {"builder", "producer"}) if (action.contains(key)) addActor(action[key]);
    if (action.contains("target") && action["target"].is_number())
        j["target"] = taskReference(static_cast<ObjectID>(action["target"].get<unsigned>()), owner, std::move(j["target"]));
    if (action.contains("template") && action["template"].is_string())
        setString(j["template"], action["template"].get_ref<const std::string &>());
    else j.erase("template");
    if (action.contains("position") && action["position"].is_array() && action["position"].size() == 3
        && std::all_of(action["position"].begin(), action["position"].end(), [](const Json &v) { return v.is_number(); }))
        reuseJson(j["position"], action["position"]);
    else j.erase("position");
    static const std::string empty;
    const std::string &reason = result.contains("reason") ? result["reason"].get_ref<const std::string &>() : empty;
    setString(j["reason"], reason.empty() ? "none" : reason.find("observable") != std::string::npos ? "unavailable_target"
        : reason.find("placement") != std::string::npos || reason.find("location") != std::string::npos ? "placement"
        : reason.find("afford") != std::string::npos || reason.find("cash") != std::string::npos ? "resources"
        : reason.find("cannot") != std::string::npos || reason.find("available") != std::string::npos ? "capability" : "invalid");
    validations[player] = std::move(j);
}
std::string TrainingBuildPlacementJSON(Int player, unsigned builder, const std::string &what, Int angle, Int bins)
{
    return placementGrid(player, builder, what, angle, bins).dump();
}
std::string TrainingObservationJSON(Int index)
{
    Player *player = ThePlayerList->getNthPlayer(index);
    if (!player) throw std::runtime_error("Unknown observation player");
    Json &snapshot = liveObservations.at(index);
    snapshot = observation(player, TheGameLogic->getFrame(), std::move(snapshot));
    return snapshot.dump();
}
// The parity check (self-play observation_format "both"): the JSON observation, then the arms catalogue's
// per-player counters rewound, so the binary observation of the same look reports the same template_stats delta.
std::string TrainingObservationJSONCheck(Int index)
{
    const size_t weapons = armsCatalog.weaponsSent.at(index), armors = armsCatalog.armorsSent.at(index);
    std::string text = TrainingObservationJSON(index);
    armsCatalog.weaponsSent[index] = weapons;
    armsCatalog.armorsSent[index] = armors;
    return text;
}
// The same observation as the replay export's direct capture writes it (7 Dec 2026): no JSON tree is built, dumped
// and parsed again per look, which was about half of a live engine's CPU. Returns this look's bytes of the
// episode's stream (the stream signature first, after TrainingObservationReset); the reader keeps the dictionaries.
std::string TrainingObservationBinary(Int index)
{
    Player *player = ThePlayerList->getNthPlayer(index);
    if (!player) throw std::runtime_error("Unknown observation player");
    if (!liveBinaryWriter) {
        liveBinaryStream.str(std::string());
        liveBinaryStream.clear();
        liveBinaryWriter = std::make_unique<training_binary::Writer<Json>>(liveBinaryStream);
        liveBinaryWriter->compress = false;
    }
    const unsigned frame = TheGameLogic->getFrame();
    static const Json noActions = Json::array();  // replay placement masks only (fullPlacementMask): never live
    directObservation(*liveBinaryWriter, player, frame, noActions, liveBinaryBuffer);
    Json record = Json::object();
    record["record"] = "sample"; record["player_index"] = index; record["frame"] = frame;
    liveBinaryWriter->write(record, &liveBinaryBuffer);
    std::string bytes = liveBinaryStream.str();
    liveBinaryStream.str(std::string());
    return bytes;
}
std::string TrainingMapJSON() { return mapFeatures().dump(); }
namespace {
Json templateCatalog()
{
    Json catalog = reservedObject(templateCount());
    for (const ThingTemplate *t = TheThingFactory->firstTemplate(); t; t = t->friend_getNextTemplate())
        catalog[std::to_string(t->getTemplateID())] = t->getName().str();
    return catalog;
}

// Belief labels only (-trainingAllPlayers): each template's KindOf names and base build cost, for unit/structure
// categories, production classes and army value. Header metadata, outside the observation contract.
Json templateInfo()
{
    Json info = reservedObject(templateCount());
    for (const ThingTemplate *t = TheThingFactory->firstTemplate(); t; t = t->friend_getNextTemplate()) {
        Json kinds = Json::array();
        for (Int bit = 0; bit < KINDOF_COUNT; ++bit)
            if (t->isKindOf(static_cast<KindOfType>(bit))) kinds.push_back(KindOfMaskType::getNameFromSingleBit(bit));
        Json entry = Json::object();
        entry["kindof"] = std::move(kinds);
        entry["cost"] = t->friend_getBuildCost();
        info[t->getName().str()] = std::move(entry);
    }
    return info;
}

} // namespace
std::string TrainingTemplateCatalogJSON() { return templateCatalog().dump(); }

Bool TrainingHasAttackMoveCommand(Object *object)
{
    return hasAttackMoveCommand(TheControlBar->findCommandSet(object->getCommandSetString()));
}

Bool TrainingCanAttack(Object *object)
{
    if (!object || object->isEffectivelyDead() || !object->isAbleToAttack()) return FALSE;
    for (Int i = 0; i < WEAPONSLOT_COUNT; ++i) {
        const WeaponSlotType slot = static_cast<WeaponSlotType>(i);
        const Weapon *weapon = object->getWeaponInWeaponSlot(slot);
        // Mine-clearing and hacking weapons do not make a worker a general
        // combat actor. The normal dispatcher still resolves the target.
        if (weapon && object->getWeaponInWeaponSlotCommandSourceMask(slot)
            && weapon->getDamageType() != DAMAGE_DISARM && weapon->getDamageType() != DAMAGE_HACK)
            return TRUE;
    }
    const ContainModuleInterface *contain = object->getContain();
    if (contain) {
        const ContainedItemsList *passengers = contain->getContainedItemsList();
        if (passengers) for (Object *passenger : *passengers)
            if (contain->isPassengerAllowedToFire(passenger->getID()) && TrainingCanAttack(passenger))
                return TRUE;
    }
    // Only where the spawns are the weapon (Stinger Site), as ActionManager attacks: a Supply Stash's one free worker
    // counts as able to attack, with its mine-clearing tool, and made the stash an attacker that ignored its orders.
    SpawnBehaviorInterface *spawn = object->isKindOf(KINDOF_SPAWNS_ARE_THE_WEAPONS) ? object->getSpawnBehaviorInterface() : nullptr;
    return spawn && spawn->canAnySlavesAttack();
}

Bool TrainingCanDock(Object *actor, Object *target)
{
    if (!actor || !target || actor == target || actor->isEffectivelyDead() || target->isEffectivelyDead()
        || !actor->getControllingPlayer() || !actor->getAIUpdateInterface()) return FALSE;
    const int player = actor->getControllingPlayer()->getPlayerIndex();
    if (target->getControllingPlayer() != actor->getControllingPlayer() && !TrainingObjectVisibleTo(target, player))
        return FALSE;
    return TheActionManager->canDockAt(actor, target, CMD_FROM_PLAYER);
}

Bool TrainingCanResumeConstruction(Object *actor, Object *target)
{
    if (!actor || !target || actor == target || actor->isEffectivelyDead() || target->isEffectivelyDead()
        || !actor->getControllingPlayer() || actor->getControllingPlayer() != target->getControllingPlayer()
        || !actor->getAIUpdateInterface() || !actor->getAIUpdateInterface()->getDozerAIInterface()) return FALSE;
    // This is an owned foundation, so no hidden opponent state enters legality.
    // The engine handles active builders and its configured post-death delay.
    return TheActionManager->canResumeConstructionOf(actor, target, CMD_FROM_PLAYER);
}

namespace {
Json observationPolicy()
{
    std::vector<const ThingTemplate *> classes;
    for (const ThingTemplate *t = TheThingFactory->firstTemplate(); t; t = t->friend_getNextTemplate())
        classes.push_back(static_cast<const ThingTemplate *>(t->getFinalOverride()));
    std::stable_sort(classes.begin(), classes.end(), [](const auto *a, const auto *b) {
        return std::strcmp(a->getName().str(), b->getName().str()) < 0;
    });
    Json excluded = reservedArray(classes.size());
    Json visibleOnly = reservedArray(classes.size());
    Json neutralExcluded = reservedArray(classes.size());
    Json effects = Json::object();
    for (size_t i = 0; i < classes.size(); ++i) {
        // Preserve the old map's sorted names and last-value-wins semantics.
        if (i+1 < classes.size() && classes[i]->getName() == classes[i+1]->getName()) continue;
        if (const int kind = effectTemplateKind(classes[i])) effects[classes[i]->getName().str()] = effectName(kind);
        if (!retainedEntityTemplate(classes[i])) { excluded.push_back(classes[i]->getName().str()); continue; }
        if (!persistentSightingTemplate(classes[i])) visibleOnly.push_back(classes[i]->getName().str());
        if (!retainedNeutralTemplate(classes[i])) neutralExcluded.push_back(classes[i]->getName().str());
    }
    Json playable = Json::array();
    for (int i = 0; i < ThePlayerList->getPlayerCount(); ++i)
        if (ThePlayerList->getNthPlayer(i)->isPlayableSide()) playable.push_back(i);
    Json result = reservedObject(8);
    result["version"] = 13;
    result["excluded_templates"] = std::move(excluded);
    // v11: excluded entity templates that appear, visible-now only, in the observation's effects list.
    result["effect_templates"] = std::move(effects);
    result["current_perception"] = "effects (projectiles, ground hazards) owned or visible now; entity firing/poisoned/burning and the drawn status (disabled icon, selling, ability flash/stream on it, stealth look, drawn ability link, victim while visibly firing) on own and visible units, false on fog ghosts; public superweapon timers; special-power sound cues audible to the player for 5 s, positioned only where the player has vision";
    result["visible_only_templates"] = std::move(visibleOnly);
    // These templates are omitted unless a playable side controls the object.
    result["neutral_excluded_templates"] = std::move(neutralExcluded);
    result["playable_players"] = std::move(playable);
    result["visibility"] = "explicit-player shroud and engine stealth look; visible foundations retained; nonowned occupants and disguised identities omitted";
    result["sighting_memory"] = "witnessed removals retired; delivery/strike and finite-lifetime objects visible only; ordinary hidden sightings frozen";
    result["neutral_entities"] = "non-playable sides keep supply, tech/capturable, garrison/transport, repair, crate, hazard, bridge and armed faction-side objects only; civilian traffic is scenery";
    return result;
}

} // namespace
std::string TrainingObservationPolicyJSON() { return observationPolicy().dump(); }

void TrainingExporterConfigure(const char *directory) { outputDirectory = directory; }
void TrainingExporterSetInterval(Int milliseconds) { intervalMilliseconds = milliseconds; }
void TrainingExporterSetPlacementMode(Bool fullMask) { fullPlacementMask = fullMask; }
void TrainingExporterSetBinaryFormat(Bool binary) { binaryFormat = binary; }
void TrainingExporterSetScheduledQuietCapture(Bool scheduled) { scheduledQuietCapture = scheduled; }
void TrainingExporterSetAllPlayers(Bool all) { allPlayersExport = all; }
Bool TrainingExporterSetGroundCache(const char *directory)
{
    groundCacheDirectory = directory ? directory : "";
    return !groundCacheDirectory.empty();
}

Bool TrainingExporterSetPlayers(const char *slots)
{
    exportedSlots = 0;
    for (const char *c = slots ? slots : ""; *c; ++c) {
        if (*c >= '0' && *c < '0' + MAX_SLOTS) exportedSlots |= 1u << (*c - '0');
        else if (*c != ',') return FALSE;
    }
    return exportedSlots != 0;
}
void TrainingExporterBuildResult(const GameMessage *message, const Object *building)
{
    forEachExport([&] {
        if (!active || failed) return;
        const auto found = std::find_if(pendingBuildCommands.begin(), pendingBuildCommands.end(),
            [message](const auto &entry) { return entry.first == message; });
        if (found == pendingBuildCommands.end()) return;
        try {
            Json result = {{"accepted", building != nullptr}, {"status", building ? "created" : "rejected"}};
            if (building) result["building_id"] = static_cast<unsigned>(building->getID());
            pendingSamples.at(found->second.first)["actions"].at(found->second.second)["build_result"] = std::move(result);
        } catch (const std::exception &e) {
            failed = true;
            printf("Training build-result capture failed: %s\n", e.what());
        }
    });
}
Bool TrainingExporterIsEnabled() { return !outputDirectory.empty(); }
void TrainingExporterServerConfigure() { replayServer = true; }
Bool TrainingExporterServerEnabled() { return replayServer; }

Int TrainingExporterServe()
{
    if (!TheGlobalData->m_headless) {
        printf("-replayServer requires -headless.\n");
        return 1;
    }
    // 062026 logic loads particle templates at engine start, so its engine serves no other logic.
    const bool started062026 = replayLogic062026();
    std::string line;
    while (std::getline(std::cin, line)) {
        // A job is {"replay", "output", "logic", "players"} (lobby slots, empty: all); a malformed one is a controller bug.
        const Json job = Json::parse(line);
        outputDirectory = job.at("output").get<std::string>();
        exportedSlots = 0;
        for (const Json &slot : job.at("players")) exportedSlots |= 1u << slot.get<unsigned>();
        if (!parseReplayLogicName(job.at("logic").get<std::string>().c_str(), TheReplayLogic))
            throw std::runtime_error("Unknown replay logic in job");
        if (replayLogic062026() != started062026)
            throw std::runtime_error("062026 replay logic needs an engine started with -replayLogic 062026");
        // The controller adds a replay's map to the private profile just before its job.
        TheMapCache->updateCache();
        const std::vector<AsciiString> replays(1, AsciiString(job.at("replay").get<std::string>().c_str()));
        const Int exitCode = ReplaySimulation::simulateReplays(replays, SIMULATE_REPLAYS_SEQUENTIAL);
        // Release the finished game now: the controller prepares this export while we idle.
        if (TheGameLogic->isInGame()) TheGameLogic->clearGameData();
        std::cout << "GAIX " << Json({{"event", "replay_done"}, {"exit_code", exitCode}}).dump() << std::endl;
    }
    return 0;
}

static Bool beginExport(const std::string &replay, const std::filesystem::path &destination);
static Bool finishExport(Bool playbackSucceeded, Bool crcMismatch);
static void captureExport();

Bool TrainingExporterBegin(const AsciiString &replay)
{
    if (!TrainingExporterIsEnabled()) return TRUE;
    try {
        std::filesystem::create_directories(outputDirectory);
    } catch (const std::exception &e) {
        printf("Training export: %s\n", e.what());
        return FALSE;
    }
    return beginExport(replay.str(), outputDirectory / (std::filesystem::path(replay.str()).filename().string()
        + (binaryFormat ? ".training.bin" : ".training.jsonl")));
}

// The export a playback of this game's replay would write: the training rows (replay_training.export's RL settings,
// play_vs_hard_ai's export_rows), or with criticSnapshots the critic's (critic_export.ai_snapshots: every player,
// 10 s, every quiet row observed). replay is its name as that playback is given it, destination the trajectory file.
Bool TrainingExporterBeginLive(const std::string &replay, const std::string &destination, Bool criticSnapshots,
                               Int criticIntervalMilliseconds)
{
    ExportContext &context = liveExports[criticSnapshots ? 1 : 0];
    if (context.active) return FALSE;  // the episode before was not finished (TrainingExporterFinishLive)
    context = ExportContext();
    liveExport = true;
    ExportContextScope scope(context);
    intervalMilliseconds = criticSnapshots ? criticIntervalMilliseconds : 100;
    binaryFormat = true;
    scheduledQuietCapture = !criticSnapshots;
    fullPlacementMask = false;
    allPlayersExport = criticSnapshots;
    return beginExport(replay, std::filesystem::path(destination));
}

Bool TrainingExporterFinishLive(Bool completed)
{
    if (!liveExport) return FALSE;
    if (completed) TrainingExporterCapturePreCommands();  // the final frame, as a playback captures it
    Bool valid = TRUE;
    forEachExport([&] { valid = finishExport(completed, FALSE) && valid; });
    liveExport = false;
    return valid;
}

static Bool beginExport(const std::string &replay, const std::filesystem::path &destination)
{
    try {
        if (!TheGlobalData->m_headless) throw std::runtime_error("Training export requires -headless");
        if (scheduledQuietCapture && !binaryFormat) throw std::runtime_error("Scheduled quiet capture requires binary format");
        finalPath = destination;
        temporaryPath = finalPath;
        temporaryPath += ".part";
        output.open(temporaryPath, std::ios::binary | std::ios::trunc);
        if (!output) throw std::runtime_error("Cannot open training output");
        binaryWriter.reset();
        if (binaryFormat) binaryWriter = std::make_unique<training_binary::Writer<Json>>(output);
        active = true;
        profileAllocations = std::getenv("GENERALS_AI_PROFILE_ALLOCATIONS") != nullptr;
        jsonAllocations = {};
        profileExport = std::getenv("GENERALS_AI_PROFILE_EXPORT") != nullptr;
        for (auto &counter : exportCounters) counter = ScopeCounter{};
        exportStarted = std::chrono::steady_clock::now();
        failed = mapWritten = false;
        samples = commands = waitSamples = crcMessages = 0;
        pendingSamples.fill(Json()); pendingCount = 0; pendingBuildCommands.clear(); pendingResolvedCommands.clear();
        for (auto &buffer : pendingDirectBuffers) buffer.clear();
        if (!liveExport) TrainingObservationReset();  // live: self-play reset did, before its exports began
        lastSample.fill(std::nullopt); lastCommand.fill(std::nullopt);
        quietDirectives.fill(QuietDirective{});
        for (auto &selection : replaySelection) selection.clear();
        for (auto &teams : replayTeams) for (auto &team : teams) team.clear();
        pendingHeader = reservedObject(22);
        pendingHeader["record"] = "header";
        pendingHeader["schema_version"] = 1;
        pendingHeader["replay"] = replay;
        pendingHeader["engine_git_sha"] = static_cast<const char *>(GitSHA1);
        pendingHeader["engine_git_dirty"] = GitUncommittedChanges;
        pendingHeader["engine_exe_crc"] = TheGlobalData->m_exeCRC;
        pendingHeader["engine_ini_crc"] = TheGlobalData->m_iniCRC;
        pendingHeader["ticks_per_second"] = static_cast<int>(LOGICFRAMES_PER_SECOND);
        pendingHeader["interval_ms"] = intervalMilliseconds;
        pendingHeader["quiet_capture"] = scheduledQuietCapture ? "scheduled" : "all";
        pendingHeader["replay_logic"] = replayLogicName(TheReplayLogic);
        pendingHeader["controlled_faction"] = EXPORTED_FACTIONS[0];
        pendingHeader["placement_mode"] = fullPlacementMask ? "full_mask" : "fast";
        pendingHeader["template_catalog"] = templateCatalog();
        pendingHeader["observation_boundary"] = "after recorder update, before this tick's command batch";
        pendingHeader["action_format"] = "ordered engine messages; selection messages retained; camera/CRC omitted";
        pendingHeader["visibility_policy"] = "per-player shroud and engine stealth look; no hidden target refresh";
        return TRUE;
    } catch (const std::exception &e) {
        printf("Training export: %s\n", e.what());
        output.close(); active = false;
        return FALSE;
    }
}

void TrainingExporterCapturePreCommands()
{
    forEachExport(captureExport);
}

static void captureExport()
{
    if (!active || failed || !TheGameLogic->isInGame() || !ThePartitionManager) return;
    ExportTimer timer(EXPORT_CAPTURE);
    try {
        flushSamples();
        if (!mapWritten) mapRecord();
        const unsigned frame = TheGameLogic->getFrame();
        // Recorded CRCs have a false origin flag; locally generated replay
        // CRCs have true. Count only the former as replay coverage evidence.
        for (GameMessage *m = TheCommandList->getFirstMessage(); m; m = m->next())
            if (m->getType() == GameMessage::MSG_LOGIC_CRC && m->getArgumentCount() > 1
                && m->getArgumentDataType(1) == ARGUMENTDATATYPE_BOOLEAN
                && !m->getArgument(1)->boolean) ++crcMessages;
        const unsigned cadence = std::max(1, (intervalMilliseconds * LOGICFRAMES_PER_SECOND + 999) / 1000);
        for (int i = 0; i < ThePlayerList->getPlayerCount(); ++i) {
            Player *p = ThePlayerList->getNthPlayer(i);
            if (!exportedFaction(p)) continue;
            Json actions = actionsFor(i);
            if (actions.empty() && frame % cadence != 0) continue;
            if (lastSample[i].has_value() && lastSample[i] == frame) continue;
            ExportTimer assembly(EXPORT_SAMPLE_ASSEMBLY);
            Json sample = std::move(pendingSamples[i]);
            if (!sample.is_object()) sample = reservedObject(9);
            setString(sample["record"], "sample");
            sample["frame"] = frame;
            sample["player_index"] = i;
            sample["delta_ticks"] = lastSample[i].has_value() ? frame - *lastSample[i] : 0;
            sample["time_seconds"] = static_cast<double>(frame) / static_cast<int>(LOGICFRAMES_PER_SECOND);
            // Belief labels only: cumulative income (supply, derricks, hackers, crates, bounty; never sells).
            // Record metadata, outside the observation contract.
            if (allPlayersExport) sample["money_earned"] = p->getScoreKeeper()->getTotalMoneyEarned();
            if (binaryFormat) sample.erase("observation");
            else sample["observation"] = observation(p, frame, std::move(sample["observation"]));
            const bool waiting = actions.empty();
            const unsigned actionCount = static_cast<unsigned>(actions.size());
            const bool observed = !scheduledQuietCapture || !waiting || !lastSample[i].has_value()
                || quietObservationWanted(i, frame);
            if (!waiting) quietDirectives[i].current = false;
            if (observed) sample.erase("light");
            else sample["light"] = true;
            setString(sample["decision"], waiting ? "wait" : "commands");
            if (actions.is_null()) actions = Json::array();
            sample["actions"] = std::move(actions);
            assembly.stop();
            // Replay selection bookkeeping is needed only for full-grid export.
            if (binaryFormat && observed)
                directObservation(*binaryWriter, p, frame, sample["actions"], pendingDirectBuffers[i]);
            else if (binaryFormat) {
                directSightingUpdate(p, frame);
                pendingDirectBuffers[i].clear();
            }
            else if (fullPlacementMask) sample["observation"]["build_placements"] = replayPlacements(i, sample["actions"]);
            sample["ticks_since_previous_command"] = lastCommand[i].has_value()
                ? Json(frame - *lastCommand[i]) : Json(nullptr);
            pendingSamples[i] = std::move(sample);
            pendingPlayers[pendingCount++] = i;
            lastSample[i] = frame;
            ++samples;
            if (waiting) ++waitSamples;
            else { lastCommand[i] = frame; commands += actionCount; }
        }
    } catch (const std::exception &e) {
        failed = true;
        printf("Training export failed: %s\n", e.what());
    }
}

Bool TrainingExporterFinish(Bool playbackSucceeded, Bool crcMismatch)
{
    if (!TrainingExporterIsEnabled()) return TRUE;
    return finishExport(playbackSucceeded, crcMismatch);
}

static Bool finishExport(Bool playbackSucceeded, Bool crcMismatch)
{
    // Live: the game is the recording, so there are no recorded CRCs to compare; playbackSucceeded = it completed.
    bool valid = active && !failed && playbackSucceeded && !crcMismatch && samples > 0 && commands > 0
        && (liveExport || (crcMessages > 0 && TheRecorder->getRecordedCRCComparisons() > 0));
    try {
        if (active) flushSamples();
        // Live: no recorded CRCs or replay stream to report; the replay's own audit is the client's (adopt_live).
        if (active && liveExport) write({{"record", "footer"}, {"valid", valid}, {"live_capture", true},
                                         {"playback_completed", static_cast<bool>(playbackSucceeded)},
                                         {"crc_mismatch", false},
                                         {"samples", samples}, {"commands", commands}, {"wait_samples", waitSamples},
                                         {"final_frame", TheGameLogic->getFrame()},
                                         {"observed_sighting_removals", observedSightingRemovals},
                                         {"temporary_sightings_forgotten", temporarySightingsForgotten},
                                         {"result", valid ? "live capture" : "not training eligible"}});
        else if (active) write({{"record", "footer"}, {"valid", valid},
                           {"playback_completed", static_cast<bool>(playbackSucceeded)},
                           {"crc_mismatch", static_cast<bool>(crcMismatch)},
                           {"recorded_crc_messages_seen", crcMessages},
                           {"recorded_crc_messages_compared", TheRecorder->getRecordedCRCComparisons()},
                           {"replay_stream_eof", static_cast<bool>(TheRecorder->reachedPlaybackEOF())},
                           {"last_recorded_command_frame", TheRecorder->getLastPlaybackCommandFrame()},
                           {"samples", samples}, {"commands", commands}, {"wait_samples", waitSamples},
                           {"final_frame", TheGameLogic->getFrame()},
                           {"observed_sighting_removals", observedSightingRemovals},
                           {"temporary_sightings_forgotten", temporarySightingsForgotten},
                           {"result", valid ? "recorded simulation CRC checks passed" : "not training eligible"}});
        output.close();
        if (active) {
            binaryWriter.reset();
            std::filesystem::path destination = finalPath;
            if (!valid) destination += ".failed";
            if (!MoveFileExW(temporaryPath.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
                throw std::runtime_error("Cannot finalize training output");
            printf("Training export: %u samples, %u commands, %u waits -> %s\n",
                   samples, commands, waitSamples, destination.string().c_str());
        }
    } catch (const std::exception &e) {
        printf("Training export finish failed: %s\n", e.what()); valid = false;
    }
    {
        // Records now survive between snapshots. Measure their actual teardown
        // once, rather than timing moved-from temporaries on every sample.
        ExportTimer destroy(EXPORT_RECORD_DESTROY);
        pendingSamples.fill(Json());
        pendingCount = 0;
        pendingBuildCommands.clear();
    pendingResolvedCommands.clear();
    }
    if (profileExport) {
        const char *names[] = {"capture", "observation", "entity", "task", "dock_targets",
                              "resume_targets", "placement", "json_write",
                              "placement_overlap", "placement_path", "placement_terrain", "command_set", "dock_scan",
                              "json_dump", "stream_write", "task_defaults", "entity_base", "capabilities", "entity_links",
                              "production", "menus", "sighting_flags", "world_scan", "sighting_copy", "visibility_grid",
                              "observation_assembly", "visibility_check", "actions", "sample_assembly", "record_destroy",
                              "direct_observation", "direct_entity", "direct_task", "commands",
                              "command_buttons", "command_object_targets", "command_targets"};
        Json timings = Json::object();
        for (int i = 0; i < EXPORT_SCOPES; ++i)
            timings[names[i]] = {{"seconds", exportCounters[i].seconds}, {"calls", exportCounters[i].calls}};
        Json report = {{"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now()-exportStarted).count()},
                       {"scopes_nested", timings}};
        printf("TrainingExportProfile %s\n", report.dump().c_str());
    }
    if (profileAllocations) {
        const AllocationCounter measured = jsonAllocations;
        printf("TrainingExportAllocations {\"json_calls\":%llu,\"json_requested_bytes\":%llu}\n",
               measured.calls, measured.bytes);
    }
    active = false;
    profileExport = false;
    profileAllocations = false;
    recordWriter.reset();
    return valid;
}
