#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <regex>
#include <unordered_map>
#include <cmath>
#include <algorithm>
using json=nlohmann::json;
int main(int argc,char**argv){if(argc<3){std::cerr<<"Usage: movie_genre model.json plot text\n";return 1;}std::ifstream f(argv[1]);if(!f){std::cerr<<"Cannot open model\n";return 1;}json b;f>>b;std::string text;for(int i=2;i<argc;i++){if(i>2)text+=' ';text+=argv[i];}std::transform(text.begin(),text.end(),text.begin(),[](unsigned char c){return std::tolower(c);});std::regex re(R"(\b\w\w+\b)");std::vector<std::string> t;for(std::sregex_iterator i(text.begin(),text.end(),re),e;i!=e;++i)t.push_back(i->str());std::vector<std::string> terms=t;for(size_t i=0;i+1<t.size();++i)terms.push_back(t[i]+" "+t[i+1]);auto vocab=b["vectorizer"]["vocabulary"];auto idf=b["vectorizer"]["idf"];std::unordered_map<int,int> counts;for(auto&s:terms)if(vocab.contains(s))counts[vocab[s].get<int>()]++;std::unordered_map<int,double>x;double norm=0;for(auto [i,n]:counts){double v=(1+std::log(n))*idf[i].get<double>();x[i]=v;norm+=v*v;}norm=std::sqrt(norm);if(norm==0)norm=1;std::vector<std::pair<double,std::string>> scores;for(size_t c=0;c<b["classes"].size();++c){double z=b["intercepts"][c];for(auto [i,v]:x)z+=b["weights"][c][i].get<double>()*v/norm;scores.push_back({z,b["classes"][c].get<std::string>()});}std::sort(scores.rbegin(),scores.rend());for(size_t i=0;i<std::min<size_t>(5,scores.size());++i)std::cout<<scores[i].second<<": "<<scores[i].first<<"\n";}
