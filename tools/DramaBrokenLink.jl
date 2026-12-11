

using URIs
import HTTP
import Sockets


#=
How links are checked
=====================

`check_drama` runs once per notebook and only *collects* links: links to this course website are checked
against the local files right away, external links are stored in `pending_links`. After all notebooks are
processed, `check_all_links()` (called from `diff.jl`) checks every unique external link in two passes:

1. Parallel across hosts: one worker per host checks that host's links one at a time, with a random
   1-2 s pause between requests, and retries temporary errors (429, 5xx, timeouts, ...) with a backoff.
   Links that still fail go to a `potentially_broken` list.
2. Sequential re-check: after all workers are done, the `potentially_broken` links are checked again, one
   at a time with long pauses. The first link that fails again is confirmed broken: we stop there and fail.

This keeps the number of requests per host low (many sites rate-limit or block bursts from CI machines)
and only fails CI for links that failed twice, minutes apart.
=#


# Set headers to mimic a real browser
const mock_browser_headers = [
    "User-Agent" => "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept" => "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,image/apng,*/*;q=0.8",
    "Accept-Language" => "en-US,en;q=0.9",
    # no "br": HTTP.jl cannot decompress brotli
    "Accept-Encoding" => "gzip, deflate",
    "DNT" => "1",
    "Connection" => "keep-alive",
    "Upgrade-Insecure-Requests" => "1",
]


# Domains (and their subdomains) that are not checked at all.
const impossible_domains = [
    "research.tue.nl",  # idk why, but seems reliable anyways
    "doi.org",  # idk why, but seems reliable anyways
    "mitpress.mit.edu", # idk why, but seems reliable anyways
    "bmlip.nl", # redirect not understood by HTTP.jl 1.0
]


# Status codes that count as "the resource exists" for specific domains (and their subdomains).
const accepted_statuses_by_domain = Dict(
    # ResearchGate is behind Cloudflare, which answers every non-browser client with 403. ResearchGate has no
    # API or allowlist for bots: https://help.researchgate.net/security-and-access/security-checks-on-researchgate
    "researchgate.net" => [403],
)


host_matches(host::AbstractString, domain::AbstractString) = host == domain || endswith(host, "." * domain)

accepted_statuses(host::AbstractString) =
    reduce(vcat, (codes for (domain, codes) in accepted_statuses_by_domain if host_matches(host, domain)); init=Int[])


# Request settings. HTTP.jl's own retries are off: `check_all_links` decides when to retry.
const request_kwargs = (;
    status_exception=false,
    retry=false,
    connect_timeout=15,
    readtimeout=30,
    headers=mock_browser_headers,
)

const first_pass_time_limit = 600 # seconds
const max_concurrent_hosts = 16


struct DramaBrokenLink <: AbstractDrama end


# Filled by `check_drama` (once per notebook), consumed by `check_all_links()`.
const pending_links = Dict{String,Set{String}}() # external URL (without fragment) => notebook paths
const skipped_links = Set{String}()
const local_link_errors = String[]


"""
Register a link found in a notebook. Links to the course website are checked locally right away, external
links are stored in `pending_links` to be checked by `check_all_links()`.

URLs can come in three types:

Some examples:

```
http://mathworld.wolfram.com/ModifiedBesselFunctionoftheSecondKind.html
https://en.wikipedia.org/wiki/Central_limit_theorem
https://en.wikipedia.org/wiki/Differential_entropy#Maximization_in_the_normal_distribution
http://www.med.mcgill.ca/epidemiology/hanley/bios601/GaussianModel/JaynesProbabilityTheory.pdf#page=250
https://en.wikipedia.org/wiki/Central_limit_theorem
https://reactivebayes.github.io/RxInfer.jl/stable/examples/basic_examples/Bayesian%20Linear%20Regression%20Tutorial/
https://github.com/bmlip/course/blob/main/assets/files/Jaynes-1990-straight-line-fitting-a-Bayesian-solution.pdf
https://bmlip.github.io/course/lectures/Density%20Estimation.html#natural-parameterization
#change-of-variable-derivation
#predictive-distribution
#matrix-calculus
```



The types:
- A web URL, like https://wikipedia.org/wiki/Central_limit_theorem
- No URL (just a fragment), like #change-of-variable-derivation
- A URL pointing to this course website. Like https://bmlip.github.io/course/lectures/Density%20Estimation.html#natural-parameterization In this case, we don't check the internet, but we check locally if that path will exist, given the new directory structure.

"""
function register_link(s::String, notebook::String)
    without_fragment = URI(s; fragment=@view("absent"[1:0]))
    host = without_fragment.host

    if any(d -> host_matches(host, d), impossible_domains)
        if s ∉ skipped_links
            push!(skipped_links, s)
            @info "The domain $(host) cannot be checked, skipping."
        end
    elseif host == "bmlip.github.io"
        path_web = without_fragment.path
        path = replace(URIs.unescapeuri(path_web), r".html$" => ".jl")

        paths = split(path, "/")
        if length(paths) >= 3
            subpath = paths[3:end]

            source_path = normpath(joinpath(source, subpath...))
            if !isfile(source_path)
                push!(local_link_errors, "The URL\n\n\t$s\n\nin $notebook does not resolve. It refers to the local notebook file\n\n\t$source_path\n\nwhich was not found.")
            end
        end
    elseif host == ""
        if without_fragment.uri == ""
            # relative hash link, TODO
        else
            push!(local_link_errors, "Checking relative URLs is not yet implemented. But Fons recommends to not use relative URLs, as they do not work consistently in all situations. The URL was: $s (in $notebook)")
        end
    else
        push!(get!(Set{String}, pending_links, string(without_fragment)), notebook)
    end
    return nothing
end



"Result of a single check of one URL."
struct LinkCheck
    ok::Bool
    "Whether retrying later might help (rate limits, bot blocks, server errors, timeouts...)."
    transient::Bool
    status::Union{Int,Nothing}
    "Seconds from a `Retry-After` header, if the server sent one."
    retry_after::Union{Float64,Nothing}
    detail::String
end

is_transient_status(status::Integer) = status in (401, 403, 408, 429) || status >= 500

function unwrap_exception_root(e)
    while true
        if e isa HTTP.ConnectError || e isa HTTP.RequestError
            e = e.error
        elseif e isa CapturedException
            e = e.ex
        else
            return e
        end
    end
end

function check_response(response, url, accepted)
    status = response.status
    if status ∈ 200:299
        LinkCheck(true, false, status, nothing, "")
    elseif status ∈ accepted
        @info "Status $(status) is accepted for this domain." url
        LinkCheck(true, false, status, nothing, "")
    else
        retry_after = tryparse(Float64, strip(HTTP.header(response, "Retry-After", "")))
        LinkCheck(false, is_transient_status(status), status, retry_after, "The server responded with status $(status).")
    end
end

"Check a URL once: a HEAD request, with a GET request as fallback (some servers do not support HEAD)."
function check_once(url::String)::LinkCheck
    accepted = accepted_statuses(URI(url).host)
    @debug "Checking link" url
    try
        result = check_response(HTTP.head(url; cookies=false, request_kwargs...), url, accepted)
        result.ok && return result

        sleep(0.5 + rand())
        return check_response(HTTP.get(url; request_kwargs...), url, accepted)
    catch e
        root = unwrap_exception_root(e)
        if root isa Sockets.DNSError && root.code == Base.UV_EAI_NONAME
            return LinkCheck(false, false, nothing, nothing, "The host $(URI(url).host) does not exist (DNS lookup failed).")
        end
        message = first(split(sprint(showerror, e), '\n'))
        return LinkCheck(false, true, nothing, nothing, "The request failed: $(message)")
    end
end

max_attempts(r::LinkCheck) = r.status in (401, 403) ? 2 : 4

backoff_seconds(r::LinkCheck, attempt::Integer) =
    min(something(r.retry_after, 5 * 2.0^attempt), 60.0) + 5 * rand()


"First pass for one host: check its links one at a time, retrying temporary errors with a backoff."
function check_host!(potentially_broken::Vector{Pair{String,String}}, urls::Vector{String}, deadline::Float64)
    for (i, url) in enumerate(urls)
        if time() > deadline
            for u in urls[i:end]
                push!(potentially_broken, u => "Not checked in the first pass, the time limit was reached.")
            end
            return
        end

        attempts = 0
        while true
            r = check_once(url)
            attempts += 1
            r.ok && break

            if r.transient && attempts < max_attempts(r)
                delay = backoff_seconds(r, attempts)
                @info "Link check failed, retrying in $(round(delay; digits=1)) s." url attempts reason = r.detail
                sleep(delay)
            else
                @warn "Link check failed, it will be checked again at the end." url attempts reason = r.detail
                push!(potentially_broken, url => r.detail)
                break
            end
        end

        # be polite: pause between requests to the same host
        i < length(urls) && sleep(1.0 + rand())
    end
end


function print_link_list(io::IO, links)
    for (url, detail) in links
        notebooks = join(sort!(collect(get(pending_links, url, Set{String}()))), ", ")
        println(io, "\t", url)
        println(io, "\t\t", detail)
        println(io, "\t\tin: ", notebooks)
        println(io)
    end
end


"""
Check all external links collected by `check_drama`, see the explanation at the top of this file.
Throws an error listing the broken links, if there are any.
"""
function check_all_links()
    t0 = time()

    urls_by_host = Dict{String,Vector{String}}()
    for url in sort!(collect(keys(pending_links)))
        push!(get!(Vector{String}, urls_by_host, URI(url).host), url)
    end
    num_links = length(pending_links)
    @info "🔗 Checking $(num_links) external links on $(length(urls_by_host)) hosts..."

    # Pass 1: hosts in parallel, one link at a time per host.
    # (`asyncmap` runs tasks on this thread, so they can safely push to the same vector.)
    potentially_broken = Pair{String,String}[]
    deadline = t0 + first_pass_time_limit
    asyncmap(collect(urls_by_host); ntasks=max_concurrent_hosts) do (host, urls)
        check_host!(potentially_broken, urls, deadline)
    end

    # Pass 2: re-check the failed links one at a time. Stop at the first link that fails again.
    confirmed_broken = Pair{String,String}[]
    not_rechecked = Pair{String,String}[]
    if !isempty(potentially_broken)
        @info "🔗 Re-checking $(length(potentially_broken)) links that failed the first pass, one at a time..."
    end
    for (i, (url, first_detail)) in enumerate(potentially_broken)
        sleep(5 + 5 * rand())
        r = check_once(url)
        if r.ok
            @warn "Link failed the first pass, but passed the re-check." url first_detail
        else
            push!(confirmed_broken, url => r.detail)
            append!(not_rechecked, potentially_broken[i+1:end])
            break
        end
    end

    @info "🔗 Link check finished." links = num_links hosts = length(urls_by_host) failed_first_pass = length(potentially_broken) confirmed_broken = length(confirmed_broken) not_rechecked = length(not_rechecked) local_errors = length(local_link_errors) seconds = round(Int, time() - t0)

    if !isempty(confirmed_broken) || !isempty(not_rechecked) || !isempty(local_link_errors)
        io = IOBuffer()
        println(io, "Broken links found.\n")
        if !isempty(confirmed_broken)
            println(io, "Broken (failed the first check and the re-check):\n")
            print_link_list(io, confirmed_broken)
        end
        if !isempty(not_rechecked)
            println(io, "Failed the first check, not re-checked (the re-check stops at the first broken link):\n")
            print_link_list(io, not_rechecked)
        end
        if !isempty(local_link_errors)
            println(io, "Links to the course website or relative links:\n")
            foreach(msg -> println(io, msg, "\n"), unique(local_link_errors))
        end
        error(String(take!(io)))
    end

    @info "✅ All links are OK."
end



const _htmlunescape_chars = Dict(
    "&lt;" => '<',
    "&gt;" => '>',
    "&quot;" => '"',
    "&amp;" => '&',
    "&#39;" => '\'',
)

function htmlunescape(s::AbstractString)
    # First replace &amp; that are part of other entities
    s = replace(s, "&amp;" => "&")

    # Then replace all known entities
    for (entity, char) in _htmlunescape_chars
        s = replace(s, entity => char)
    end

    # Handle numeric entities (&#34; or &#x22;)

    pat1 = r"&#(\d+);"
    pat2 = r"&#x([0-9a-fA-F]+);"

    s = replace(s, pat1 => m -> Char(parse(Int, match(pat1, m).captures[1])))
    s = replace(s, pat2 => m -> Char(parse(Int, match(pat2, m).captures[1], base=16)))

    return s
end



const href_pattern = r"<a\s+[^>]*?href=['\"](.*?)['\"]"

# Only collects the links of this notebook, `check_all_links()` checks them after all notebooks are processed.
function PlutoNotebookComparison.check_drama(::DramaBrokenLink, di::DramaContext)
    for (cell_id, cell) in di.new_state["cell_results"]
        b = string(cell["output"]["body"])
        for m in eachmatch(href_pattern, b)
            register_link(htmlunescape(m.captures[1]), di.new_path)
        end
    end
end


PlutoNotebookComparison.should_check_drama(::DramaBrokenLink, di::DramaContext) = true


