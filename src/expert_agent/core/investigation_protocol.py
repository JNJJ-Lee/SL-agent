"""Explicit JSON shapes shared by prompt and local structural validation.

This checks representation only. Scoped rules still own scientific permissions.
No optional JSON-schema library is required by the backend.
"""
from copy import deepcopy


def response_schema(stage,tools):
    text=dict(type='string',minLength=1,maxLength=2400)
    ident=dict(type='string',minLength=1,maxLength=64)
    def array(items,maximum=64,minimum=0):return dict(type='array',items=items,maxItems=maximum,minItems=minimum)
    def obj(properties,optional=()):return dict(type='object',properties=properties,required=[k for k in properties if k not in optional],additionalProperties=False)
    ids=array(ident)
    image=obj(dict(id=ident,members=ids))
    grouping=obj(dict(id=ident,groups=array(image),reason=text,refs=array(text,minimum=1)))
    source=obj(dict(id=ident,image_ids=ids))
    partition=obj(dict(id=ident,image_grouping_id=ident,groups=array(source),reason=text))
    scenario=obj(dict(id=ident,members=ids,configuration_types=array(dict(type='string',enum=['arc','ring','fold_cusp','compact_multiple','mixed','multi_source','undetermined']),7,1),
        image_groupings=array(grouping),source_partitions=array(partition),reason=text))
    grade=dict(type='string',enum=['not_executed'])
    if stage=='propose':return obj(dict(scenarios=array(scenario,3),reason=text,ABC_status=grade),optional=['reason','ABC_status'])
    nullable=dict(type=['string','null'])
    claim=obj(dict(id=ident,hypothesis_id=ident,family=ident,scope_members=ids,
        source_partition_id=nullable,source_group_id=nullable,proposition=ident,fact_ids=array(text,minimum=1),
        quantity={**ident,'description':'ONE exact operand name as a STRING. Never a list. Every cited fact must contain this same operand.'},
        assessment=dict(type='string',enum=['description','qualitative_support','qualitative_concern','unknown','not_applicable']),reason=text))
    competitor=obj(dict(kind=dict(type='string',enum=['ordinary_neighbours_or_projection','intrinsic_galaxy_structure','foreground_or_measurement_bias']),
        state=dict(type='string',enum=['not_tested','unresolved']),reason=text,fact_ids=array(text,minimum=1)))
    review=obj(dict(hypothesis_id=ident,basis_fact_ids=array(text,minimum=1),relationship_interpretation=text,
        competitor=competitor,limitations=array(text,5,1)))
    comparison=obj(dict(left=ident,right=ident,preference=dict(type='string',enum=['left','right','undecided']),claim_ids=ids,query_ids=array(ident,2),reason=text))
    query=obj(dict(id=ident,tool=dict(type='string',enum=list(tools)),arguments=dict(type='object'),question=text,
        hypothesis_id=ident,target_members=ids,discriminates=text))
    update=obj(dict(query_id=ident,hypothesis_id=ident,result_refs=array(text,8,1),change=text))
    return obj(dict(claims=array(claim,6),reviews=array(review,6),comparisons=array(comparison,15),queries=array(query,2),
        updates=array(update,2),new_scenarios=array(scenario,3),next_action=dict(type='string',enum=['query','reconsider','finish']),
        summary=text,stop_reason=dict(type='string',enum=['specific_question','tools_cannot_resolve','sufficient_diagnostic_record','budget_limit']),ABC_status=grade))


def shape_errors(value,schema,path='$'):
    """Bounded aggregate feedback with exact paths; never repairs an answer."""
    errors=[]
    def visit(v,s,p):
        if len(errors)>=12:return
        kinds=s.get('type');kinds=kinds if isinstance(kinds,list) else [kinds]
        actual='null' if v is None else 'object' if isinstance(v,dict) else 'array' if isinstance(v,list) else 'string' if isinstance(v,str) else 'boolean' if isinstance(v,bool) else 'number' if type(v) in (int,float) else 'unsupported'
        if actual not in kinds:errors.append(p+': expected '+str(s.get('type')));return
        if 'enum' in s and v not in s['enum']:errors.append(p+': outside allowed enum')
        if actual=='object':
            properties=s.get('properties',{})
            for k in s.get('required',[]):
                if k not in v:errors.append(p+'.'+k+': missing required field')
            for k,x in v.items():
                if k in properties:visit(x,properties[k],p+'.'+k)
                elif s.get('additionalProperties') is False:errors.append(p+'.'+k+': unexpected field')
        elif actual=='array':
            if not s.get('minItems',0)<=len(v)<=s.get('maxItems',1024):errors.append(p+': array length out of bounds')
            for i,x in enumerate(v[:64]):visit(x,s['items'],p+'['+str(i)+']')
        elif actual=='string' and not s.get('minLength',0)<=len(v)<=s.get('maxLength',150000):errors.append(p+': text length out of bounds')
    visit(value,deepcopy(schema),path)
    return errors[:12]
